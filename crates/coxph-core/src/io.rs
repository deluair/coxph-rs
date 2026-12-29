//! Zero-dependency streaming CSV reader (supporting `f64`, `i64`, and `String` columns)
//! and structured JSON serializer for survival datasets and model outputs.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::data::{CompetingRisksData, SurvivalData};
use crate::error::{CoxphError, Result};
use crate::linalg::Matrix;

/// Parses a single RFC-4180 CSV line into fields, supporting quoted commas and `""` escapes.
pub fn parse_csv_line(line: &str) -> Result<Vec<String>> {
    let bytes = line.as_bytes();
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut i = 0;

    while i < bytes.len() {
        let ch = line[i..]
            .chars()
            .next()
            .ok_or_else(|| CoxphError::IoParse {
                message: "invalid UTF-8 boundary in CSV line".to_string(),
            })?;
        let ch_len = ch.len_utf8();

        if in_quotes {
            if ch == '"' {
                if i + ch_len < bytes.len() && bytes[i + ch_len] == b'"' {
                    current.push('"');
                    i += ch_len + 1;
                    continue;
                }
                in_quotes = false;
            } else {
                current.push(ch);
            }
        } else {
            match ch {
                ',' => {
                    fields.push(current.trim().to_string());
                    current.clear();
                }
                '"' if current.trim().is_empty() => {
                    current.clear();
                    in_quotes = true;
                }
                '\r' | '\n' => {}
                _ => current.push(ch),
            }
        }
        i += ch_len;
    }

    if in_quotes {
        return Err(CoxphError::IoParse {
            message: "unterminated quoted field in CSV line".to_string(),
        });
    }
    fields.push(current.trim().to_string());
    Ok(fields)
}

#[inline]
fn parse_f64_field(s: &str, line_number: usize, col_idx: usize) -> Result<f64> {
    let val: f64 = s.parse().map_err(|_| CoxphError::IoParse {
        message: format!(
            "failed to parse f64 at CSV line {line_number}, col {}: '{s}'",
            col_idx + 1
        ),
    })?;
    if !val.is_finite() {
        return Err(CoxphError::NonFiniteValue {
            field: format!("col_{col_idx}"),
            index: line_number,
        });
    }
    Ok(val)
}

#[inline]
fn parse_i64_field(s: &str, line_number: usize, col_idx: usize) -> Result<i64> {
    if let Ok(v) = s.parse::<i64>() {
        return Ok(v);
    }
    if let Ok(f) = s.parse::<f64>() {
        if f.is_finite() && f.fract() == 0.0 && f >= (i64::MIN as f64) && f <= (i64::MAX as f64) {
            return Ok(f as i64);
        }
    }
    Err(CoxphError::IoParse {
        message: format!(
            "failed to parse i64 at CSV line {line_number}, col {}: '{s}'",
            col_idx + 1
        ),
    })
}

#[inline]
fn parse_event_bool_field(s: &str, line_number: usize, col_idx: usize) -> Result<bool> {
    match s {
        "0" | "0.0" | "false" | "FALSE" | "False" => Ok(false),
        "1" | "1.0" | "true" | "TRUE" | "True" => Ok(true),
        _ => Err(CoxphError::IoParse {
            message: format!(
                "expected binary event indicator (0/1 or true/false) at CSV line {line_number}, col {}: '{s}'",
                col_idx + 1
            ),
        }),
    }
}

enum CsvRowFields<'a> {
    Ranges {
        line: &'a str,
        ranges: &'a [(usize, usize)],
    },
    Owned(&'a [String]),
}

/// Zero-allocation slice view over a single CSV row.
pub struct CsvSliceRow<'a> {
    /// 1-based line number in the source CSV.
    pub line_number: usize,
    fields: CsvRowFields<'a>,
}

impl<'a> CsvSliceRow<'a> {
    /// Number of fields in this row.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        match self.fields {
            CsvRowFields::Ranges { ranges, .. } => ranges.len(),
            CsvRowFields::Owned(owned) => owned.len(),
        }
    }

    /// Returns `true` if the row has zero fields.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the raw `&str` slice at `col_idx`.
    #[inline]
    pub fn get_str(&self, col_idx: usize) -> Result<&'a str> {
        match self.fields {
            CsvRowFields::Ranges { line, ranges } => ranges
                .get(col_idx)
                .map(|&(s, e)| line[s..e].trim())
                .ok_or_else(|| CoxphError::DimensionMismatch {
                    context: format!("CSV line {} column {col_idx}", self.line_number),
                    expected: col_idx + 1,
                    actual: ranges.len(),
                }),
            CsvRowFields::Owned(owned) => owned.get(col_idx).map(String::as_str).ok_or_else(|| {
                CoxphError::DimensionMismatch {
                    context: format!("CSV line {} column {col_idx}", self.line_number),
                    expected: col_idx + 1,
                    actual: owned.len(),
                }
            }),
        }
    }

    /// Parses column `col_idx` as a finite `f64`.
    #[inline]
    pub fn get_f64(&self, col_idx: usize) -> Result<f64> {
        parse_f64_field(self.get_str(col_idx)?, self.line_number, col_idx)
    }

    /// Parses column `col_idx` as an `i64`.
    #[inline]
    pub fn get_i64(&self, col_idx: usize) -> Result<i64> {
        parse_i64_field(self.get_str(col_idx)?, self.line_number, col_idx)
    }

    /// Parses column `col_idx` as a binary event indicator.
    #[inline]
    pub fn get_event_bool(&self, col_idx: usize) -> Result<bool> {
        parse_event_bool_field(self.get_str(col_idx)?, self.line_number, col_idx)
    }
}

/// A single row yielded by [`CsvStreamReader`].
#[derive(Debug, Clone)]
pub struct CsvRow {
    /// 1-based line number in the source CSV.
    pub line_number: usize,
    /// Parsed field strings for this row.
    pub fields: Vec<String>,
}

impl CsvRow {
    /// Returns the raw string field at `col_idx`.
    pub fn get_str(&self, col_idx: usize) -> Result<&str> {
        self.fields
            .get(col_idx)
            .map(String::as_str)
            .ok_or_else(|| CoxphError::DimensionMismatch {
                context: format!("CSV line {} column {col_idx}", self.line_number),
                expected: col_idx + 1,
                actual: self.fields.len(),
            })
    }

    /// Parses column `col_idx` as a finite `f64`.
    pub fn get_f64(&self, col_idx: usize) -> Result<f64> {
        parse_f64_field(self.get_str(col_idx)?, self.line_number, col_idx)
    }

    /// Parses column `col_idx` as an `i64` (also accepting exact integer floats like `1.0`).
    pub fn get_i64(&self, col_idx: usize) -> Result<i64> {
        parse_i64_field(self.get_str(col_idx)?, self.line_number, col_idx)
    }

    /// Parses column `col_idx` as a binary event indicator (`0`/`1`, `false`/`true`).
    pub fn get_event_bool(&self, col_idx: usize) -> Result<bool> {
        parse_event_bool_field(self.get_str(col_idx)?, self.line_number, col_idx)
    }
}

/// Fast streaming CSV reader over any [`BufRead`] source.
pub struct CsvStreamReader<R: BufRead> {
    reader: R,
    headers: Vec<String>,
    header_map: HashMap<String, usize>,
    line_buf: String,
    line_number: usize,
}

impl CsvStreamReader<BufReader<File>> {
    /// Opens a CSV file at `path` for streaming reads.
    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path)?;
        Self::from_buf_read(BufReader::with_capacity(256 * 1024, file))
    }
}

impl<R: BufRead> CsvStreamReader<R> {
    /// Initializes a streaming CSV reader from any [`BufRead`], parsing the header row.
    pub fn from_buf_read(mut reader: R) -> Result<Self> {
        let mut line_buf = String::new();
        let n = reader.read_line(&mut line_buf)?;
        if n == 0 {
            return Err(CoxphError::EmptyData);
        }
        // Strip optional UTF-8 BOM.
        let clean = line_buf.strip_prefix('\u{feff}').unwrap_or(&line_buf);
        let headers = parse_csv_line(clean)?;
        if headers.is_empty() || headers.iter().all(|h| h.is_empty()) {
            return Err(CoxphError::IoParse {
                message: "CSV header line is empty".to_string(),
            });
        }
        let mut header_map = HashMap::with_capacity(headers.len());
        for (idx, h) in headers.iter().enumerate() {
            header_map.insert(h.clone(), idx);
        }
        line_buf.clear();
        Ok(Self {
            reader,
            headers,
            header_map,
            line_buf,
            line_number: 1,
        })
    }

    /// Returns the parsed header column names.
    #[must_use]
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Looks up a column index by exact header name.
    #[must_use]
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.header_map.get(name).copied()
    }

    /// Looks up a required column index, returning a typed error if absent.
    pub fn require_column(&self, name: &str) -> Result<usize> {
        self.column_index(name).ok_or_else(|| CoxphError::IoParse {
            message: format!("required CSV column '{name}' not found"),
        })
    }

    /// Reads the next non-empty CSV row, validating column count against the header.
    pub fn next_row(&mut self) -> Result<Option<CsvRow>> {
        let ncols = self.headers.len();
        loop {
            self.line_buf.clear();
            let bytes_read = self.reader.read_line(&mut self.line_buf)?;
            if bytes_read == 0 {
                return Ok(None);
            }
            self.line_number += 1;
            if self.line_buf.trim().is_empty() {
                continue;
            }
            let fields = parse_csv_line(&self.line_buf)?;
            if fields.len() != ncols {
                return Err(CoxphError::DimensionMismatch {
                    context: format!("CSV line {}", self.line_number),
                    expected: ncols,
                    actual: fields.len(),
                });
            }
            return Ok(Some(CsvRow {
                line_number: self.line_number,
                fields,
            }));
        }
    }

    /// Streams every remaining row with zero per-row heap allocations on unquoted lines.
    pub fn for_each_row_slices<F>(&mut self, mut visit: F) -> Result<()>
    where
        F: FnMut(CsvSliceRow<'_>) -> Result<()>,
    {
        let ncols = self.headers.len();
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(ncols);

        loop {
            self.line_buf.clear();
            let bytes_read = self.reader.read_line(&mut self.line_buf)?;
            if bytes_read == 0 {
                return Ok(());
            }
            self.line_number += 1;
            let trimmed_line = self.line_buf.trim_end_matches(['\r', '\n']);
            if trimmed_line.trim().is_empty() {
                continue;
            }

            if !trimmed_line.as_bytes().contains(&b'"') {
                ranges.clear();
                let bytes = trimmed_line.as_bytes();
                let mut start = 0usize;
                for (pos, &b) in bytes.iter().enumerate() {
                    if b == b',' {
                        ranges.push((start, pos));
                        start = pos + 1;
                    }
                }
                ranges.push((start, bytes.len()));
                if ranges.len() != ncols {
                    return Err(CoxphError::DimensionMismatch {
                        context: format!("CSV line {}", self.line_number),
                        expected: ncols,
                        actual: ranges.len(),
                    });
                }
                visit(CsvSliceRow {
                    line_number: self.line_number,
                    fields: CsvRowFields::Ranges {
                        line: trimmed_line,
                        ranges: &ranges,
                    },
                })?;
            } else {
                let owned = parse_csv_line(trimmed_line)?;
                if owned.len() != ncols {
                    return Err(CoxphError::DimensionMismatch {
                        context: format!("CSV line {}", self.line_number),
                        expected: ncols,
                        actual: owned.len(),
                    });
                }
                visit(CsvSliceRow {
                    line_number: self.line_number,
                    fields: CsvRowFields::Owned(&owned),
                })?;
            }
        }
    }
}

/// Collision-free encoder mapping arbitrary CSV stratum labels to `usize` IDs.
///
/// Preserves exact numeric IDs for non-negative integer labels while guaranteeing
/// that non-numeric labels never collide with numeric IDs in mixed columns.
#[derive(Debug, Default)]
pub struct StrataEncoder {
    map: HashMap<String, usize>,
    used: HashSet<usize>,
    next_id: usize,
}

impl StrataEncoder {
    /// Creates an empty stratum label encoder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Encodes `label` to a deterministic, collision-free `usize` stratum ID.
    pub fn encode(&mut self, label: &str) -> usize {
        if let Some(&existing) = self.map.get(label) {
            return existing;
        }
        let id = if let Ok(v) = label.parse::<usize>() {
            if !self.used.contains(&v) {
                v
            } else {
                while self.used.contains(&self.next_id) {
                    self.next_id += 1;
                }
                let fresh = self.next_id;
                self.next_id += 1;
                fresh
            }
        } else {
            while self.used.contains(&self.next_id) {
                self.next_id += 1;
            }
            let fresh = self.next_id;
            self.next_id += 1;
            fresh
        };
        self.used.insert(id);
        self.map.insert(label.to_string(), id);
        id
    }
}

/// Streams a CSV source directly into a [`SurvivalData`] container.
pub fn read_survival_csv<R: BufRead>(
    reader: R,
    time_col: &str,
    event_col: &str,
    covariate_cols: &[&str],
    strata_col: Option<&str>,
    weight_col: Option<&str>,
    offset_col: Option<&str>,
) -> Result<SurvivalData> {
    let mut csv = CsvStreamReader::from_buf_read(reader)?;
    let t_idx = csv.require_column(time_col)?;
    let e_idx = csv.require_column(event_col)?;
    let mut x_indices = Vec::with_capacity(covariate_cols.len());
    for &c in covariate_cols {
        x_indices.push(csv.require_column(c)?);
    }
    let s_idx = match strata_col {
        Some(name) => Some(csv.require_column(name)?),
        None => None,
    };
    let w_idx = match weight_col {
        Some(name) => Some(csv.require_column(name)?),
        None => None,
    };
    let o_idx = match offset_col {
        Some(name) => Some(csv.require_column(name)?),
        None => None,
    };

    let mut times = Vec::new();
    let mut events = Vec::new();
    let mut x_flat = Vec::new();
    let mut strata_raw = Vec::new();
    let mut strata_enc = StrataEncoder::new();
    let mut weights = Vec::new();
    let mut offsets = Vec::new();

    csv.for_each_row_slices(|row| {
        times.push(row.get_f64(t_idx)?);
        events.push(row.get_event_bool(e_idx)?);
        for &xi in &x_indices {
            x_flat.push(row.get_f64(xi)?);
        }
        if let Some(si) = s_idx {
            strata_raw.push(strata_enc.encode(row.get_str(si)?));
        }
        if let Some(wi) = w_idx {
            weights.push(row.get_f64(wi)?);
        }
        if let Some(oi) = o_idx {
            offsets.push(row.get_f64(oi)?);
        }
        Ok(())
    })?;

    let n = times.len();
    let mut data = if covariate_cols.is_empty() {
        SurvivalData::new(times, events)?
    } else {
        let mat = Matrix::from_row_major(n, covariate_cols.len(), x_flat)?;
        let names = covariate_cols.iter().map(|&s| s.to_string()).collect();
        SurvivalData::with_covariates(times, events, mat, Some(names))?
    };
    if s_idx.is_some() {
        data = data.with_strata(strata_raw)?;
    }
    if w_idx.is_some() {
        data = data.with_weights(weights)?;
    }
    if o_idx.is_some() {
        data = data.with_offsets(offsets)?;
    }
    Ok(data)
}

/// Streams a CSV source directly into a [`CompetingRisksData`] container.
pub fn read_competing_risks_csv<R: BufRead>(
    reader: R,
    time_col: &str,
    status_col: &str,
    covariate_cols: &[&str],
    weight_col: Option<&str>,
) -> Result<CompetingRisksData> {
    let mut csv = CsvStreamReader::from_buf_read(reader)?;
    let t_idx = csv.require_column(time_col)?;
    let s_idx = csv.require_column(status_col)?;
    let mut x_indices = Vec::with_capacity(covariate_cols.len());
    for &c in covariate_cols {
        x_indices.push(csv.require_column(c)?);
    }
    let w_idx = match weight_col {
        Some(name) => Some(csv.require_column(name)?),
        None => None,
    };

    let mut times = Vec::new();
    let mut status = Vec::new();
    let mut x_flat = Vec::new();
    let mut weights = Vec::new();

    csv.for_each_row_slices(|row| {
        times.push(row.get_f64(t_idx)?);
        let code = row.get_i64(s_idx)?;
        if !(0..=255).contains(&code) {
            return Err(CoxphError::IoParse {
                message: format!(
                    "status code out of u8 range at CSV line {}: {code}",
                    row.line_number
                ),
            });
        }
        status.push(code as u8);
        for &xi in &x_indices {
            x_flat.push(row.get_f64(xi)?);
        }
        if let Some(wi) = w_idx {
            weights.push(row.get_f64(wi)?);
        }
        Ok(())
    })?;

    let n = times.len();
    let mut data = if covariate_cols.is_empty() {
        CompetingRisksData::new(times, status)?
    } else {
        let mat = Matrix::from_row_major(n, covariate_cols.len(), x_flat)?;
        let names = covariate_cols.iter().map(|&s| s.to_string()).collect();
        CompetingRisksData::with_covariates(times, status, mat, Some(names))?
    };
    if w_idx.is_some() {
        data.weights = Some(weights);
        data.validate()?;
    }
    Ok(data)
}

/// Parsed numeric CSV table with header names and row-major `f64` rows.
#[derive(Debug, Clone)]
pub struct CsvTable {
    /// Column headers from the first line of the CSV file.
    pub headers: Vec<String>,
    /// Data rows, each of length `headers.len()`.
    pub rows: Vec<Vec<f64>>,
}

impl CsvTable {
    /// Reads a numeric CSV file with a single header row into memory.
    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        Self::from_buf_read(reader)
    }

    /// Parses a numeric CSV table from any [`BufRead`] source.
    pub fn from_buf_read<R: BufRead>(reader: R) -> Result<Self> {
        let mut csv = CsvStreamReader::from_buf_read(reader)?;
        let headers = csv.headers().to_vec();
        let ncols = headers.len();
        let mut rows = Vec::new();
        while let Some(row) = csv.next_row()? {
            let mut vals = Vec::with_capacity(ncols);
            for col in 0..ncols {
                vals.push(row.get_f64(col)?);
            }
            rows.push(vals);
        }
        Ok(Self { headers, rows })
    }

    /// Finds the index of a column by exact header name.
    #[must_use]
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    /// Extracts a single column by index into a `Vec<f64>`.
    pub fn column(&self, idx: usize) -> Result<Vec<f64>> {
        if idx >= self.headers.len() {
            return Err(CoxphError::InvalidParameter {
                name: "column_index".to_string(),
                reason: format!(
                    "index {idx} out of bounds for {} columns",
                    self.headers.len()
                ),
            });
        }
        Ok(self.rows.iter().map(|r| r[idx]).collect())
    }
}

/// Escapes a Rust string as a valid JSON string literal (including quotes).
#[must_use]
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Formats an `f64` as a valid full-precision IEEE-754 JSON number (or `null` if non-finite).
#[must_use]
pub fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.16e}")
    } else {
        "null".to_string()
    }
}

/// Formats a slice of `f64` values as a JSON array.
#[must_use]
pub fn json_f64_array(values: &[f64]) -> String {
    let mut out = String::from("[");
    for (i, &v) in values.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&json_f64(v));
    }
    out.push(']');
    out
}

/// Zero-dependency structured JSON value tree for deterministic serialization.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// JSON integer.
    Int(i64),
    /// JSON unsigned integer.
    UInt(usize),
    /// JSON floating-point number (serialized as `null` if non-finite).
    Float(f64),
    /// JSON string.
    Str(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// Ordered JSON object preserving key insertion order.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Constructs a JSON array of floats.
    #[must_use]
    pub fn float_array(values: &[f64]) -> Self {
        Self::Array(values.iter().map(|&v| Self::Float(v)).collect())
    }

    /// Constructs a JSON array of strings.
    #[must_use]
    pub fn string_array(values: &[String]) -> Self {
        Self::Array(values.iter().map(|s| Self::Str(s.clone())).collect())
    }

    /// Serializes this value into a compact JSON string.
    #[must_use]
    pub fn to_compact_string(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    /// Serializes this value into a human-readable indented JSON string.
    #[must_use]
    pub fn to_pretty_string(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(n) => {
                let _ = write!(out, "{n}");
            }
            Self::UInt(n) => {
                let _ = write!(out, "{n}");
            }
            Self::Float(v) => out.push_str(&json_f64(*v)),
            Self::Str(s) => out.push_str(&json_escape(s)),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&json_escape(k));
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            Self::Null
            | Self::Bool(_)
            | Self::Int(_)
            | Self::UInt(_)
            | Self::Float(_)
            | Self::Str(_) => {
                self.write_compact(out);
            }
            Self::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                let all_primitive = items.iter().all(|v| {
                    matches!(
                        v,
                        Self::Null
                            | Self::Bool(_)
                            | Self::Int(_)
                            | Self::UInt(_)
                            | Self::Float(_)
                            | Self::Str(_)
                    )
                });
                if all_primitive {
                    out.push('[');
                    for (i, item) in items.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        item.write_compact(out);
                    }
                    out.push(']');
                } else {
                    out.push_str("[\n");
                    let next_indent = indent + 2;
                    for (i, item) in items.iter().enumerate() {
                        if i > 0 {
                            out.push_str(",\n");
                        }
                        for _ in 0..next_indent {
                            out.push(' ');
                        }
                        item.write_pretty(out, next_indent);
                    }
                    out.push('\n');
                    for _ in 0..indent {
                        out.push(' ');
                    }
                    out.push(']');
                }
            }
            Self::Object(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                let next_indent = indent + 2;
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    for _ in 0..next_indent {
                        out.push(' ');
                    }
                    out.push_str(&json_escape(k));
                    out.push_str(": ");
                    v.write_pretty(out, next_indent);
                }
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push('}');
            }
        }
    }
}
