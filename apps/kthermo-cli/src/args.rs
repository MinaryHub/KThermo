//! Command line parsing: a word, number or option that cannot be used is an error, never a default.

use std::fmt;
use std::path::PathBuf;

use kthermo_core::cycles::CycleKind;
use kthermo_core::doe::DoeTemplate;
use kthermo_core::fluids::FluidKind;
use kthermo_core::mesh3d::ThermalPreset3D;
use kthermo_core::reliability::FanCurvePreset;

/// The command was called the wrong way; the program ends with exit code 2.
#[derive(Debug)]
pub struct UsageError(pub String);

impl fmt::Display for UsageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UsageError {}

pub type Usage<T> = Result<T, UsageError>;

/// Smallest and largest accepted number, and how to say it.
#[derive(Clone, Copy)]
pub struct Range(pub f64, pub f64, pub &'static str);

pub const ABOVE_ZERO: Range = Range(f64::MIN_POSITIVE, f64::MAX, "> 0");
pub const ZERO_OR_MORE: Range = Range(0.0, f64::MAX, ">= 0");

/// The arguments of one command.
pub struct Args {
    words: Vec<String>,
    options: Vec<(String, String)>,
}

impl Args {
    /// Sorts the arguments into words and `--options`. `flags` stand alone, `valued` take a value
    /// (`--csv out.csv` or `--csv=out.csv`).
    pub fn parse(raw: &[String], max_words: usize, flags: &[&str], valued: &[&str]) -> Usage<Self> {
        let mut words = Vec::new();
        let mut options = Vec::new();
        let mut rest = raw.iter().peekable();
        while let Some(arg) = rest.next() {
            // `-5` is a number, not an option.
            if !arg.starts_with('-') || arg.parse::<f64>().is_ok() {
                if words.len() == max_words {
                    return Err(UsageError(format!(
                        "필요 없는 인수입니다 / Unexpected argument: {arg}"
                    )));
                }
                words.push(arg.clone());
                continue;
            }
            if flags.contains(&arg.as_str()) {
                options.push((arg.clone(), String::new()));
                continue;
            }
            let (name, inline) = match arg.split_once('=') {
                Some((name, value)) => (name, Some(value.to_string())),
                None => (arg.as_str(), None),
            };
            if !valued.contains(&name) {
                let known = [flags, valued].concat().join(", ");
                return Err(UsageError(format!(
                    "알 수 없는 옵션입니다 / Unknown option: {arg} (사용 가능 / available: {})",
                    if known.is_empty() { "-" } else { &known }
                )));
            }
            let value = inline
                .or_else(|| rest.next_if(|v| !v.starts_with("--")).cloned())
                .filter(|v| !v.is_empty())
                .ok_or_else(|| {
                    UsageError(format!(
                        "{name} 뒤에 값이 필요합니다 / {name} needs a value"
                    ))
                })?;
            options.push((name.to_string(), value));
        }
        Ok(Self { words, options })
    }

    pub fn word(&self, at: usize) -> Option<&str> {
        self.words.get(at).map(String::as_str)
    }

    pub fn has(&self, flag: &str) -> bool {
        self.option(flag).is_some()
    }

    fn option(&self, name: &str) -> Option<&str> {
        let mut last_first = self.options.iter().rev();
        last_first
            .find(|(n, _)| n == name)
            .map(|(_, value)| value.as_str())
    }

    /// The number at a position, if there is one.
    pub fn number(&self, at: usize, what: &str, range: Range) -> Usage<Option<f64>> {
        self.word(at).map(|t| number(t, what, range)).transpose()
    }

    pub fn number_option(&self, name: &str, range: Range) -> Usage<Option<f64>> {
        self.option(name)
            .map(|t| number(t, name, range))
            .transpose()
    }

    /// The whole number from 1 to `max` at a position, if there is one.
    pub fn count(&self, at: usize, what: &str, max: usize) -> Usage<Option<usize>> {
        let Some(text) = self.word(at) else {
            return Ok(None);
        };
        match text.parse() {
            Ok(n) if (1..=max).contains(&n) => Ok(Some(n)),
            _ => Err(UsageError(format!(
                "{what}: 사용할 수 없는 숫자입니다 / not a usable number: {text} (1, 2, ... {max})"
            ))),
        }
    }

    /// The file to write given with an option.
    pub fn output(&self, name: &str) -> Usage<Option<PathBuf>> {
        self.option(name).map(output_path).transpose()
    }

    pub fn preset(&self) -> Usage<ThermalPreset3D> {
        const ALIASES: [(&str, ThermalPreset3D); 20] = [
            ("cpu", ThermalPreset3D::CpuFinnedHeatsink),
            ("battery", ThermalPreset3D::BatteryPackCooling),
            ("pipe", ThermalPreset3D::InsulatedSteamPipe),
            ("pcb", ThermalPreset3D::MultiChipPcb),
            ("jet", ThermalPreset3D::JetEngineTurbineBlade),
            ("charger", ThermalPreset3D::SealedChargerAdapter),
            ("led", ThermalPreset3D::HighPowerLedLamp),
            ("laptop", ThermalPreset3D::LaptopHeatpipeCooler),
            ("motor", ThermalPreset3D::MotorDriverEnclosure),
            ("turbine", ThermalPreset3D::JetEngineTurbineBlade),
            ("jetturbine", ThermalPreset3D::JetEngineTurbineBlade),
            ("blade", ThermalPreset3D::JetEngineTurbineBlade),
            ("adapter", ThermalPreset3D::SealedChargerAdapter),
            ("gan", ThermalPreset3D::SealedChargerAdapter),
            ("lamp", ThermalPreset3D::HighPowerLedLamp),
            ("floodlight", ThermalPreset3D::HighPowerLedLamp),
            ("heatpipe", ThermalPreset3D::LaptopHeatpipeCooler),
            ("minipc", ThermalPreset3D::LaptopHeatpipeCooler),
            ("enclosure", ThermalPreset3D::MotorDriverEnclosure),
            ("driver", ThermalPreset3D::MotorDriverEnclosure),
        ];
        let default = ThermalPreset3D::CpuFinnedHeatsink;
        self.choice(0, "모델 / model", default, &ThermalPreset3D::ALL, &ALIASES)
    }

    pub fn cycle(&self) -> Usage<CycleKind> {
        const ALIASES: [(&str, CycleKind); 11] = [
            ("ccgt", CycleKind::CombinedCycle),
            ("sco2", CycleKind::SupercriticalCo2),
            ("orc", CycleKind::OrganicRankine),
            ("vcc", CycleKind::VaporCompression),
            ("jet", CycleKind::Turbojet),
            ("jetengine", CycleKind::Turbojet),
            ("combined", CycleKind::CombinedCycle),
            ("heatpump", CycleKind::VaporCompression),
            ("gasturbine", CycleKind::Brayton),
            ("steam", CycleKind::Rankine),
            ("gasoline", CycleKind::Otto),
        ];
        let default = CycleKind::Rankine;
        self.choice(0, "사이클 / cycle", default, &CycleKind::ALL, &ALIASES)
    }

    pub fn doe_template(&self) -> Usage<DoeTemplate> {
        const ALIASES: [(&str, DoeTemplate); 9] = [
            ("materialairflow", DoeTemplate::MaterialVsAirflow),
            ("tim", DoeTemplate::TimSensitivity),
            ("power", DoeTemplate::PowerLoadSweep),
            ("ambient", DoeTemplate::AmbientMarginSweep),
            ("material", DoeTemplate::MaterialVsAirflow),
            ("airflow", DoeTemplate::MaterialVsAirflow),
            ("contact", DoeTemplate::TimSensitivity),
            ("load", DoeTemplate::PowerLoadSweep),
            ("margin", DoeTemplate::AmbientMarginSweep),
        ];
        let default = DoeTemplate::MaterialVsAirflow;
        self.choice(
            1,
            "비교 항목 / template",
            default,
            &DoeTemplate::ALL,
            &ALIASES,
        )
    }

    pub fn fan(&self) -> Usage<FanCurvePreset> {
        const ALIASES: [(&str, FanCurvePreset); 7] = [
            ("40mm", FanCurvePreset::Compact40mm),
            ("80mm", FanCurvePreset::Server80mmHighStatic),
            ("120mm", FanCurvePreset::Desktop120mmQuiet),
            ("blower", FanCurvePreset::IndustrialBlower),
            ("40", FanCurvePreset::Compact40mm),
            ("80", FanCurvePreset::Server80mmHighStatic),
            ("120", FanCurvePreset::Desktop120mmQuiet),
        ];
        let default = FanCurvePreset::Server80mmHighStatic;
        self.choice(1, "팬 / fan", default, &FanCurvePreset::ALL, &ALIASES)
    }

    pub fn fluid(&self) -> Usage<FluidKind> {
        let Some(name) = self.word(0) else {
            return Ok(FluidKind::Water);
        };
        FluidKind::from_name(name).ok_or_else(|| unknown("유체 / fluid", name, &FluidKind::ALL))
    }

    /// The word at a position as one of `all`, by its full name or an alias.
    fn choice<T: Copy + fmt::Debug>(
        &self,
        at: usize,
        what: &str,
        default: T,
        all: &[T],
        aliases: &[(&str, T)],
    ) -> Usage<T> {
        let Some(given) = self.word(at) else {
            return Ok(default);
        };
        let wanted = given.to_lowercase().replace(['-', '_', ' '], "");
        let by_alias = aliases.iter().find(|(name, _)| *name == wanted);
        let by_name = || {
            all.iter()
                .find(|v| format!("{v:?}").to_lowercase() == wanted)
        };
        by_alias
            .map(|(_, v)| v)
            .or_else(by_name)
            .copied()
            .ok_or_else(|| unknown(what, given, all))
    }
}

fn unknown<T: fmt::Debug>(what: &str, given: &str, all: &[T]) -> UsageError {
    let names: Vec<String> = all.iter().map(|v| format!("{v:?}")).collect();
    UsageError(format!(
        "{what}: 알 수 없는 이름입니다 / unknown name: {given} (사용 가능 / available: {})",
        names.join(", ")
    ))
}

fn number(text: &str, what: &str, range: Range) -> Usage<f64> {
    let Range(min, max, allowed) = range;
    match text.parse::<f64>() {
        Ok(v) if (min..=max).contains(&v) => Ok(v),
        _ => Err(UsageError(format!(
            "{what}: 사용할 수 없는 숫자입니다 / not a usable number: {text} ({allowed})"
        ))),
    }
}

/// Checks the place of an output file now rather than after a long calculation.
pub fn output_path(text: &str) -> Usage<PathBuf> {
    let path = PathBuf::from(text);
    let folder = path.parent().filter(|p| !p.as_os_str().is_empty());
    if path.is_dir() || folder.is_some_and(|f| !f.is_dir()) {
        return Err(UsageError(format!(
            "이 위치에 파일을 쓸 수 없습니다 (폴더 없음) / Cannot write a file there (no such folder): {text}"
        )));
    }
    Ok(path)
}
