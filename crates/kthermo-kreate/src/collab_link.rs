//! Live Kreate Collaborative Session client (`kreate-collab`, TCP 7878 / `kreate-relay`).
//!
//! Enables real-time geometry delta synchronization between `Kreate` and `KThermo` across:
//! - Same desktop PC (alternative to `bridge.json`)
//! - Separate workstations over LAN / VPN
//! - **Android mobile KThermo ↔ Desktop PC Kreate** over Wi-Fi / relay!

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use kreate_collab::client::{Connection, Incoming};
use kreate_collab::wire::Msg;
use kreate_collab::DEFAULT_PORT;
use kreate_scene::Document;
use kthermo_core::materials::SolidMaterialId;
use kthermo_core::mesh3d::BodyPart;
use kthermo_core::project::KreateThermalAssignment;

use crate::bridge_client::KreateObjectSummary;
use crate::native_io::{
    bodies_from_kreate_document, is_kthermo_helper_object, summaries_from_kreate_document,
};

const DEFAULT_ROOM: &str = "main";

/// Default Kreate collaboration relay TCP port (`7878`).
pub const KREATE_COLLAB_DEFAULT_PORT: u16 = DEFAULT_PORT;

/// Live events emitted by [`KreateSessionLink::poll`].
#[derive(Clone, Debug)]
pub enum KreateSessionEvent {
    /// Connected and authenticated to a seeded Kreate shared session.
    Joined { site: u16, peers: usize },
    /// Connected to relay, waiting for a Kreate host to seed the initial scene.
    WaitingForScene,
    /// Initial snapshot or incremental `KSZ1` delta patch was applied to the live scene.
    SceneUpdated { body_count: usize, edits: u64 },
    /// Connection refused, lost, or failed — automatic reconnect will be attempted.
    Offline(String),
}

/// Real-time subscriber link to a Kreate shared session (`kreate-collab` / `kreate-relay`).
pub struct KreateSessionLink {
    address: String,
    room: String,
    key: String,
    conn: Option<Connection>,
    doc: Document,
    live: bool,
    edits: u64,
    peers: usize,
    next_try: Instant,
}

impl KreateSessionLink {
    /// Creates a new live session link. If `address` omits a port, defaults to `:7878`.
    pub fn new(address: &str, key: &str) -> Self {
        Self::with_room(address, DEFAULT_ROOM, key)
    }

    /// Creates a new live session link targeting an explicit room name.
    pub fn with_room(address: &str, room: &str, key: &str) -> Self {
        let trimmed = address.trim();
        let addr = if trimmed.contains(':') {
            trimmed.to_string()
        } else {
            format!("{trimmed}:{DEFAULT_PORT}")
        };
        let room_clean = if room.trim().is_empty() {
            DEFAULT_ROOM.to_string()
        } else {
            room.trim().to_string()
        };
        Self {
            address: addr,
            room: room_clean,
            key: key.trim().to_string(),
            conn: None,
            doc: Document::new(),
            live: false,
            edits: 0,
            peers: 0,
            next_try: Instant::now(),
        }
    }

    pub fn address(&self) -> &str {
        &self.address
    }

    pub fn room(&self) -> &str {
        &self.room
    }

    pub fn is_live(&self) -> bool {
        self.live
    }

    pub fn edits(&self) -> u64 {
        self.edits
    }

    pub fn peers(&self) -> usize {
        self.peers
    }

    /// Returns object summaries from the currently synced live `kreate_scene::Document`.
    pub fn object_summaries(&self) -> Vec<KreateObjectSummary> {
        summaries_from_kreate_document(&self.doc)
    }

    /// Extracts triangulated world-space `BodyPart`s from the synced live Kreate document.
    pub fn extract_bodies(
        &self,
        default_material: SolidMaterialId,
        assignments: &BTreeMap<String, KreateThermalAssignment>,
    ) -> Result<Vec<BodyPart>, String> {
        bodies_from_kreate_document(&self.doc, None, default_material, assignments)
    }

    /// Non-blocking frame poll: opens/reopens connection on backoff and drains all arriving frames.
    pub fn poll(&mut self) -> Vec<KreateSessionEvent> {
        let mut events = Vec::new();
        if self.conn.is_none() && Instant::now() >= self.next_try {
            match Connection::open(&self.address, "KThermo", &self.room, &self.key) {
                Ok(c) => self.conn = Some(c),
                Err(e) => {
                    self.next_try = Instant::now() + Duration::from_secs(2);
                    events.push(KreateSessionEvent::Offline(e.to_string()));
                    return events;
                }
            }
        }

        let arrived = match &self.conn {
            Some(c) => c.poll(),
            None => Vec::new(),
        };

        for item in arrived {
            match item {
                Incoming::Frame(frame) => match frame.msg {
                    Msg::Welcome {
                        site,
                        peers,
                        seeded,
                        ..
                    } => {
                        self.peers = peers.len();
                        if !seeded {
                            // Never overwrite an unseeded session with an empty scene; wait for Kreate host.
                            self.conn = None;
                            self.live = false;
                            self.next_try = Instant::now() + Duration::from_secs(2);
                            events.push(KreateSessionEvent::WaitingForScene);
                            break;
                        }
                        events.push(KreateSessionEvent::Joined {
                            site,
                            peers: self.peers,
                        });
                    }
                    Msg::Snapshot { .. } => {
                        let mut fresh = Document::new();
                        match kreate_io::sync::apply(&mut fresh, &frame.body) {
                            Ok(_) => {
                                self.doc = fresh;
                                self.live = true;
                                self.edits = 0;
                                let cnt = self
                                    .doc
                                    .objects()
                                    .filter(|(_, o)| {
                                        o.mesh().is_some() && !is_kthermo_helper_object(&o.name)
                                    })
                                    .count();
                                events.push(KreateSessionEvent::SceneUpdated {
                                    body_count: cnt,
                                    edits: 0,
                                });
                            }
                            Err(e) => {
                                self.conn = None;
                                self.live = false;
                                self.next_try = Instant::now() + Duration::from_secs(2);
                                events.push(KreateSessionEvent::Offline(e.to_string()));
                                break;
                            }
                        }
                    }
                    Msg::Applied { .. } if self.live => {
                        match kreate_io::sync::decode(&frame.body) {
                            Ok((patch, changes)) => {
                                self.doc.apply_patch(&patch, &changes);
                                self.edits += 1;
                                let cnt = self
                                    .doc
                                    .objects()
                                    .filter(|(_, o)| {
                                        o.mesh().is_some() && !is_kthermo_helper_object(&o.name)
                                    })
                                    .count();
                                events.push(KreateSessionEvent::SceneUpdated {
                                    body_count: cnt,
                                    edits: self.edits,
                                });
                            }
                            Err(e) => {
                                self.conn = None;
                                self.live = false;
                                self.next_try = Instant::now() + Duration::from_secs(2);
                                events.push(KreateSessionEvent::Offline(e.to_string()));
                                break;
                            }
                        }
                    }
                    Msg::Refused { reason } => {
                        self.conn = None;
                        self.live = false;
                        self.next_try = Instant::now() + Duration::from_secs(3);
                        events.push(KreateSessionEvent::Offline(reason));
                        break;
                    }
                    _ => {}
                },
                Incoming::Closed(reason) => {
                    self.conn = None;
                    self.live = false;
                    self.next_try = Instant::now() + Duration::from_secs(2);
                    events.push(KreateSessionEvent::Offline(reason));
                    break;
                }
            }
        }
        events
    }
}
