//! Stats JSON of l1._job (same shape as json.dump(st, indent=1, ensure_ascii=False))

use serde_json::{Map, Value};

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub input: String,
    pub rows_in: u64,
    pub rows_out: u64,
    pub chars_in: u64,
    pub chars_out: u64,
    /// (name, dropped, changed) in pipeline order
    pub ops: Vec<(String, u64, u64)>,
    /// in order of first appearance (Python dict)
    pub reasons: Vec<(String, u64)>,
    pub seconds: f64,
    /// position of a task split by row groups (absent for unsplit tasks -> same keys as Python)
    pub part: Option<Value>,
    /// time breakdown for the log (not written to the JSON)
    pub prof: String,
}

impl Stats {
    pub fn new(input: &str, names: &[&str]) -> Self {
        Stats {
            input: input.to_string(),
            ops: names.iter().map(|n| (n.to_string(), 0, 0)).collect(),
            ..Default::default()
        }
    }

    pub fn add_reason(&mut self, r: &str, k: u64) {
        if let Some(e) = self.reasons.iter_mut().find(|(n, _)| n == r) {
            e.1 += k;
        } else {
            self.reasons.push((r.to_string(), k));
        }
    }

    pub fn to_value(&self) -> Value {
        let mut m = Map::new();
        m.insert("input".into(), self.input.clone().into());
        m.insert("rows_in".into(), self.rows_in.into());
        m.insert("rows_out".into(), self.rows_out.into());
        m.insert("chars_in".into(), self.chars_in.into());
        m.insert("chars_out".into(), self.chars_out.into());
        let mut ops = Map::new();
        for (n, d, c) in &self.ops {
            let mut o = Map::new();
            o.insert("dropped".into(), (*d).into());
            o.insert("changed".into(), (*c).into());
            ops.insert(n.clone(), Value::Object(o));
        }
        m.insert("ops".into(), Value::Object(ops));
        let mut rs = Map::new();
        for (n, k) in &self.reasons {
            rs.insert(n.clone(), (*k).into());
        }
        m.insert("fw_quality_reasons".into(), Value::Object(rs));
        m.insert("seconds".into(), Value::from((self.seconds * 10.0).round() / 10.0));
        if let Some(p) = &self.part {
            m.insert("part".into(), p.clone());
        }
        Value::Object(m)
    }

    pub fn from_value(v: &Value) -> Option<Stats> {
        let o = v.as_object()?;
        let mut s = Stats {
            input: o.get("input")?.as_str()?.to_string(),
            rows_in: o.get("rows_in")?.as_u64()?,
            rows_out: o.get("rows_out")?.as_u64()?,
            chars_in: o.get("chars_in")?.as_u64()?,
            chars_out: o.get("chars_out")?.as_u64()?,
            seconds: o.get("seconds").and_then(|x| x.as_f64()).unwrap_or(0.0),
            part: o.get("part").cloned(),
            ..Default::default()
        };
        for (n, x) in o.get("ops")?.as_object()? {
            s.ops.push((n.clone(), x.get("dropped")?.as_u64()?, x.get("changed")?.as_u64()?));
        }
        for (n, k) in o.get("fw_quality_reasons")?.as_object()? {
            s.reasons.push((n.clone(), k.as_u64()?));
        }
        Some(s)
    }

    /// merge several parts in order
    pub fn merge(&mut self, o: &Stats) {
        self.rows_in += o.rows_in;
        self.rows_out += o.rows_out;
        self.chars_in += o.chars_in;
        self.chars_out += o.chars_out;
        for (n, d, c) in &o.ops {
            if let Some(e) = self.ops.iter_mut().find(|e| &e.0 == n) {
                e.1 += d;
                e.2 += c;
            } else {
                self.ops.push((n.clone(), *d, *c));
            }
        }
        for (n, k) in &o.reasons {
            self.add_reason(n, *k);
        }
        self.seconds += o.seconds;
    }
}

/// Same text as Python json.dump(..., indent=1, ensure_ascii=False) (no trailing newline)
pub fn py_json(v: &Value) -> String {
    use serde::Serialize;
    let mut buf = Vec::new();
    let fmt = serde_json::ser::PrettyFormatter::with_indent(b" ");
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, fmt);
    v.serialize(&mut ser).unwrap();
    String::from_utf8(buf).unwrap()
}
