//! Checks `tools/call` arguments against the `inputSchema` published by `tools/list`.
//!
//! An AI client cannot see that an argument was ignored: a misspelled key, a string where a number
//! belongs, or an unknown preset would otherwise be answered with the numbers of a *different*
//! model. Every call therefore goes through [`normalise`], which either returns arguments that match
//! the schema exactly (canonical enum names, integral numbers as integers, `null` removed) or an
//! explanation the client can act on.

use serde_json::{Map, Number, Value};

use kthermo_core::fluids::FluidKind;
use kthermo_core::materials::SolidMaterialId;

/// Longest text argument accepted (paths, names, document numbers).
const MAX_TEXT_CHARS: usize = 4096;

/// Short names accepted in addition to the names published in the schema.
const ALIASES: [(&str, &str, &str); 41] = [
    ("preset", "jetturbine", "JetEngineTurbineBlade"),
    ("preset", "turbineblade", "JetEngineTurbineBlade"),
    ("preset", "jet", "JetEngineTurbineBlade"),
    ("preset", "charger", "SealedChargerAdapter"),
    ("preset", "adapter", "SealedChargerAdapter"),
    ("preset", "led", "HighPowerLedLamp"),
    ("preset", "lamp", "HighPowerLedLamp"),
    ("preset", "laptop", "LaptopHeatpipeCooler"),
    ("preset", "heatpipe", "LaptopHeatpipeCooler"),
    ("preset", "motor", "MotorDriverEnclosure"),
    ("preset", "enclosure", "MotorDriverEnclosure"),
    ("kind", "jet", "Turbojet"),
    ("kind", "jetengine", "Turbojet"),
    ("kind", "ccgt", "CombinedCycle"),
    ("kind", "combined", "CombinedCycle"),
    ("kind", "sco2", "SupercriticalCo2"),
    ("kind", "orc", "OrganicRankine"),
    ("kind", "vcc", "VaporCompression"),
    ("kind", "heatpump", "VaporCompression"),
    ("cad_unit", "auto", "AutoDetect"),
    ("cad_unit", "millimeter", "mm"),
    ("cad_unit", "millimeters", "mm"),
    ("cad_unit", "meter", "m"),
    ("cad_unit", "meters", "m"),
    ("cad_unit", "inch", "in"),
    ("cad_unit", "inches", "in"),
    ("template", "material", "MaterialVsAirflow"),
    ("template", "airflow", "MaterialVsAirflow"),
    ("template", "tim", "TimSensitivity"),
    ("template", "contact", "TimSensitivity"),
    ("template", "power", "PowerLoadSweep"),
    ("template", "load", "PowerLoadSweep"),
    ("template", "ambient", "AmbientMarginSweep"),
    ("template", "margin", "AmbientMarginSweep"),
    ("fan_preset", "40", "Compact40mm"),
    ("fan_preset", "40mm", "Compact40mm"),
    ("fan_preset", "80", "Server80mmHighStatic"),
    ("fan_preset", "80mm", "Server80mmHighStatic"),
    ("fan_preset", "120", "Desktop120mmQuiet"),
    ("fan_preset", "120mm", "Desktop120mmQuiet"),
    ("fan_preset", "blower", "IndustrialBlower"),
];

/// Returns the arguments in the exact form described by `schema`, or why they cannot be used.
pub(crate) fn normalise(schema: &Value, args: &Value) -> Result<Value, String> {
    match args {
        Value::Null => object(schema, &Map::new(), ""),
        Value::Object(map) => object(schema, map, ""),
        other => Err(format!(
            "arguments는 JSON 객체여야 합니다 ({} 받음) / `arguments` must be a JSON object, got {}",
            type_name(other),
            type_name(other)
        )),
    }
}

fn object(schema: &Value, given: &Map<String, Value>, at: &str) -> Result<Value, String> {
    let empty = Map::new();
    let props = schema
        .get("properties")
        .and_then(Value::as_object)
        .unwrap_or(&empty);
    let mut out = Map::new();
    for (key, value) in given {
        let path = join(at, key);
        let Some(prop) = props.get(key) else {
            let known: Vec<&str> = props.keys().map(String::as_str).collect();
            let hint = closest(key, &known)
                .map(|k| format!(" `{k}`을(를) 의미했나요? / Did you mean `{k}`?"))
                .unwrap_or_default();
            return Err(format!(
                "알 수 없는 인자 `{path}` / Unknown argument `{path}`.{hint} (사용 가능 / allowed: {})",
                if known.is_empty() {
                    "-".to_string()
                } else {
                    known.join(", ")
                }
            ));
        };
        // Many clients send `null` for "not given".
        if !value.is_null() {
            out.insert(key.clone(), check(prop, value, key, &path)?);
        }
    }
    for key in schema
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
    {
        if !out.contains_key(key) {
            let path = join(at, key);
            return Err(format!(
                "필수 인자 `{path}` 이(가) 없습니다 / Missing required argument `{path}`"
            ));
        }
    }
    Ok(Value::Object(out))
}

fn check(schema: &Value, value: &Value, key: &str, path: &str) -> Result<Value, String> {
    let expected = schema.get("type").and_then(Value::as_str).unwrap_or("any");
    let mismatch = || {
        format!(
            "`{path}` 값의 형식이 잘못되었습니다: {expected} 필요, {} 받음 / `{path}` must be of type {expected}, got {}",
            type_name(value),
            type_name(value)
        )
    };
    match expected {
        "string" => {
            let text = value.as_str().ok_or_else(mismatch)?;
            string(schema, text, key, path).map(Value::String)
        }
        "boolean" => value.as_bool().map(Value::Bool).ok_or_else(mismatch),
        "number" => {
            let v = value.as_f64().ok_or_else(mismatch)?;
            in_range(schema, v, path)?;
            Ok(value.clone())
        }
        "integer" => {
            // 36.0 is the integer 36 in JSON Schema; `Value::as_u64` alone would ignore it.
            let v = value.as_f64().ok_or_else(mismatch)?;
            if v.fract() != 0.0 || v.abs() > 9.0e15 {
                return Err(mismatch());
            }
            in_range(schema, v, path)?;
            Ok(Value::Number(Number::from(v as i64)))
        }
        "array" => {
            let items = value.as_array().ok_or_else(mismatch)?;
            let limit = |name: &str| schema.get(name).and_then(Value::as_u64);
            let (min, max) = (limit("minItems"), limit("maxItems"));
            let len = items.len() as u64;
            if min.is_some_and(|m| len < m) || max.is_some_and(|m| len > m) {
                return Err(format!(
                    "`{path}` 항목 수 {len}개는 허용 범위({} ~ {})를 벗어납니다 / `{path}` has {len} items, allowed {} to {}",
                    min.unwrap_or(0),
                    max.map_or("∞".to_string(), |m| m.to_string()),
                    min.unwrap_or(0),
                    max.map_or("∞".to_string(), |m| m.to_string()),
                ));
            }
            let none = Value::Null;
            let item_schema = schema.get("items").unwrap_or(&none);
            items
                .iter()
                .enumerate()
                .map(|(i, item)| check(item_schema, item, key, &format!("{path}[{i}]")))
                .collect::<Result<Vec<_>, _>>()
                .map(Value::Array)
        }
        "object" => object(schema, value.as_object().ok_or_else(mismatch)?, path),
        _ => Ok(value.clone()),
    }
}

fn string(schema: &Value, text: &str, key: &str, path: &str) -> Result<String, String> {
    if text.chars().count() > MAX_TEXT_CHARS {
        return Err(format!(
            "`{path}` 값이 너무 깁니다 (최대 {MAX_TEXT_CHARS}자) / `{path}` is longer than {MAX_TEXT_CHARS} characters"
        ));
    }
    if text.contains('\0') {
        return Err(format!(
            "`{path}` 값에 NUL 문자가 있습니다 / `{path}` contains a NUL character"
        ));
    }
    if let Some(allowed) = schema.get("enum").and_then(Value::as_array) {
        let allowed: Vec<&str> = allowed.iter().filter_map(Value::as_str).collect();
        let wanted = squash(text);
        let canonical = allowed
            .iter()
            .copied()
            .find(|a| *a == text)
            .or_else(|| allowed.iter().copied().find(|a| squash(a) == wanted))
            .or_else(|| {
                ALIASES
                    .iter()
                    .filter(|(prop, alias, _)| *prop == key && *alias == wanted)
                    .map(|(_, _, name)| *name)
                    .find(|name| allowed.contains(name))
            });
        return canonical.map(str::to_string).ok_or_else(|| {
            format!(
                "`{path}` 에 사용할 수 없는 값입니다: \"{text}\" / Unsupported value for `{path}`: \"{text}\". (사용 가능 / allowed: {})",
                allowed.join(", ")
            )
        });
    }
    let known = match key {
        "fluid" | "cfd_fluid" => FluidKind::from_name(text).is_some(),
        "material" | "default_material" => SolidMaterialId::from_name(text).is_some(),
        _ => true,
    };
    if !known {
        let names: Vec<String> = if key.ends_with("fluid") {
            FluidKind::ALL.iter().map(|f| f.code().into()).collect()
        } else {
            SolidMaterialId::PRESETS
                .iter()
                .map(|m| format!("{m:?}"))
                .collect()
        };
        let what = if key.ends_with("fluid") {
            ("유체", "fluid")
        } else {
            ("재료", "material")
        };
        return Err(format!(
            "지원하지 않는 {} `{path}`: \"{text}\" / Unknown {}: \"{text}\". (사용 가능 / allowed: {})",
            what.0,
            what.1,
            names.join(", ")
        ));
    }
    Ok(text.to_string())
}

fn in_range(schema: &Value, v: f64, path: &str) -> Result<(), String> {
    let limit = |name: &str| schema.get(name).and_then(Value::as_f64);
    let (min, max) = (limit("minimum"), limit("maximum"));
    if v.is_finite() && min.is_none_or(|m| v >= m) && max.is_none_or(|m| v <= m) {
        return Ok(());
    }
    let show = |b: Option<f64>, open: &str| b.map_or(open.to_string(), |b| format!("{b}"));
    Err(format!(
        "`{path}` = {v} 은(는) 허용 범위({} ~ {})를 벗어납니다 / `{path}` = {v} is outside the allowed range {} to {}",
        show(min, "-∞"),
        show(max, "∞"),
        show(min, "-∞"),
        show(max, "∞")
    ))
}

fn squash(s: &str) -> String {
    s.chars()
        .filter(|c| !matches!(c, ' ' | '-' | '_'))
        .flat_map(char::to_lowercase)
        .collect()
}

fn join(at: &str, key: &str) -> String {
    if at.is_empty() {
        key.to_string()
    } else {
        format!("{at}.{key}")
    }
}

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// The published name a misspelled or unit-less key most likely stands for.
fn closest<'a>(key: &str, known: &[&'a str]) -> Option<&'a str> {
    let wanted = squash(key);
    if wanted.len() < 3 || wanted.len() > 64 {
        return None;
    }
    known
        .iter()
        .map(|k| {
            let name = squash(k);
            let distance = if name.contains(&wanted) || wanted.contains(&name) {
                1
            } else {
                edit_distance(&wanted, &name)
            };
            (distance, *k)
        })
        .filter(|(d, _)| *d <= (wanted.len() / 3).max(1))
        .min_by_key(|(d, _)| *d)
        .map(|(_, k)| k)
}

fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let substituted = diagonal + usize::from(ca != *cb);
            diagonal = row[j + 1];
            row[j + 1] = substituted.min(diagonal + 1).min(row[j] + 1);
        }
    }
    row[b.len()]
}
