// ---------------------------------------------------------------------------
// Hand-rolled safetensors reader (F32 only — the zoos ship plain F32 state
// dicts; anything else refuses loud). katgpt-dec stays zero-dep; the header
// parser is a tiny JSON subset reader (the safetensors header shape only).
// ---------------------------------------------------------------------------

struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

#[derive(Clone, Debug)]
enum JValue {
    Str(String),
    Num(f64),
    Arr(Vec<JValue>),
    Obj(BTreeMap<String, JValue>),
}

impl JValue {
    fn as_str(&self) -> Option<&str> {
        match self {
            JValue::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_u64(&self) -> Option<u64> {
        match self {
            JValue::Num(n) if *n >= 0.0 && n.fract() == 0.0 => Some(*n as u64),
            _ => None,
        }
    }
    fn as_array(&self) -> Option<&[JValue]> {
        match self {
            JValue::Arr(a) => Some(a),
            _ => None,
        }
    }
    fn get(&self, k: &str) -> Option<&JValue> {
        match self {
            JValue::Obj(m) => m.get(k),
            _ => None,
        }
    }
}

struct JParser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> JParser<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && (self.s[self.i] as char).is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn object(&mut self) -> Result<JValue, String> {
        self.ws();
        if self.s.get(self.i) != Some(&b'{') {
            return Err(format!("expected '{{' at {}", self.i));
        }
        self.i += 1;
        let mut m = BTreeMap::new();
        self.ws();
        if self.s.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Ok(JValue::Obj(m));
        }
        loop {
            self.ws();
            let k = self.string()?;
            self.ws();
            if self.s.get(self.i) != Some(&b':') {
                return Err(format!("expected ':' at {}", self.i));
            }
            self.i += 1;
            let v = self.value()?;
            m.insert(k, v);
            self.ws();
            match self.s.get(self.i) {
                Some(&b',') => {
                    self.i += 1;
                }
                Some(&b'}') => {
                    self.i += 1;
                    return Ok(JValue::Obj(m));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.i)),
            }
        }
    }
    fn value(&mut self) -> Result<JValue, String> {
        self.ws();
        match self.s.get(self.i) {
            Some(&b'{') => self.object(),
            Some(&b'"') => Ok(JValue::Str(self.string()?)),
            Some(&b'[') => {
                self.i += 1;
                let mut a = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(JValue::Arr(a));
                }
                loop {
                    a.push(self.value()?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(&b',') => {
                            self.i += 1;
                        }
                        Some(&b']') => {
                            self.i += 1;
                            return Ok(JValue::Arr(a));
                        }
                        _ => return Err(format!("bad array at {}", self.i)),
                    }
                }
            }
            Some(_) => {
                let start = self.i;
                while self.i < self.s.len()
                    && matches!(
                        self.s[self.i],
                        b'-' | b'.' | b'0'..=b'9' | b'e' | b'E' | b'+'
                    )
                {
                    self.i += 1;
                }
                let t = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| "bad number")?;
                t.parse::<f64>()
                    .map(JValue::Num)
                    .map_err(|e| format!("num '{t}': {e}"))
            }
            None => Err("unexpected end".into()),
        }
    }
    fn string(&mut self) -> Result<String, String> {
        self.ws();
        if self.s.get(self.i) != Some(&b'"') {
            return Err(format!("expected '\"' at {}", self.i));
        }
        self.i += 1;
        let start = self.i;
        while self.i < self.s.len() && self.s[self.i] != b'"' {
            if self.s[self.i] == b'\\' {
                self.i += 1;
            }
            self.i += 1;
        }
        let t = std::str::from_utf8(&self.s[start..self.i])
            .map_err(|_| "bad string")?
            .to_string();
        self.i += 1;
        Ok(t)
    }
}

fn read_safetensors(path: &Path) -> Result<Vec<(String, Tensor)>, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() < 8 {
        return Err(format!("{}: too short", path.display()));
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    if 8 + header_len > bytes.len() {
        return Err(format!("{}: header out of range", path.display()));
    }
    let s = std::str::from_utf8(&bytes[8..8 + header_len])
        .map_err(|e| format!("{}: header utf8: {e}", path.display()))?;
    let mut p = JParser {
        s: s.as_bytes(),
        i: 0,
    };
    let root = p.object()?;
    let entries = match &root {
        JValue::Obj(m) => m,
        _ => return Err(format!("{}: header not an object", path.display())),
    };
    let mut out: Vec<(String, Tensor)> = Vec::new();
    for (name, spec) in entries {
        if name == "__metadata__" {
            continue;
        }
        let dtype = spec
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("{}: {name}: no dtype", path.display()))?;
        let shape: Vec<usize> = spec
            .get("shape")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64())
                    .map(|x| x as usize)
                    .collect()
            })
            .unwrap_or_default();
        let off: Vec<usize> = spec
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64())
                    .map(|x| x as usize)
                    .collect()
            })
            .ok_or_else(|| format!("{}: {name}: no offsets", path.display()))?;
        if off.len() != 2 {
            return Err(format!("{}: {name}: bad offsets", path.display()));
        }
        let lo = 8 + header_len + off[0];
        let hi = 8 + header_len + off[1];
        if hi > bytes.len() || lo > hi {
            return Err(format!("{}: {name}: offsets out of range", path.display()));
        }
        let raw = &bytes[lo..hi];
        // F32 direct; F16 widened (deterministic IEEE half→single widening,
        // the exact-mantissa/exponent shift — bit-deterministic); I64 narrowed
        // through f64 (the zoos' only I64 is BN `num_batches_tracked`, small
        // counts — an inexact cast refuses loud instead of rounding silently).
        let data: Vec<f32> = match dtype {
            "F32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            "F16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            "I64" => raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| {
                    let v = i64::from_le_bytes(*c);
                    let f = v as f64;
                    if f as i64 != v {
                        panic!(
                            "{}: {name}: I64 value {v} not exactly representable",
                            path.display()
                        );
                    }
                    f as f32
                })
                .collect(),
            other => {
                return Err(format!(
                    "{}: {name}: dtype {other} unsupported",
                    path.display()
                ));
            }
        };
        out.push((name.clone(), Tensor { shape, data }));
    }
    // BTreeMap iteration is sorted — the pinned (Issue-940) tensor order.
    Ok(out)
}

/// IEEE binary16 → binary32 widening (exact by construction: the half's
/// mantissa shifts left, the exponent re-biases; subnormals handled).
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h & 0x7c00) >> 10;
    let man = h & 0x03ff;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // subnormal: normalize
            let mut e = 0u32;
            let mut m = man;
            while m & 0x0400 == 0 {
                m <<= 1;
                e += 1;
            }
            m &= 0x03ff;
            let biased = 127u32 - 15 - e + 1;
            sign | (biased << 23) | ((m as u32) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | ((man as u32) << 13) // inf / nan
    } else {
        sign | ((exp as u32 + 127 - 15) << 23) | ((man as u32) << 13)
    };
    f32::from_bits(bits)
}

/// Token-row shape for a tensor: `[d0, rest...]` -> rows d0, width prod(rest);
/// 1-D -> one row.
fn rows_width(shape: &[usize]) -> (usize, usize) {
    match shape.len() {
        0 => (1, 1),
        1 => (1, shape[0].max(1)),
        _ => {
            let w: usize = shape[1..].iter().product::<usize>().max(1);
            (shape[0], w)
        }
    }
}
