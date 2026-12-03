//! The C interface in `include/gufo/logit_sampler.h`.

use std::ffi::c_void;

use gufo_ffi::guard;

use crate::selected::Allowed;
use crate::types::Sink;
use crate::types::{
    Error, GufoSamplingCandidate, GufoSamplingConfig, GufoSamplingLogprob, GufoSamplingPenalty,
    GufoSamplingProbability, GufoSamplingStatus, Result,
};
use crate::{build, constrained, draw, greedy, linear, logprobs, rng, selected};

pub type GufoSamplingAppendFn = Option<
    unsafe extern "C" fn(
        context: *mut c_void,
        entries: *const GufoSamplingProbability,
        len: usize,
    ) -> bool,
>;
pub type GufoSamplingAllowsFn =
    Option<unsafe extern "C" fn(context: *mut c_void, token: u32) -> bool>;

/// A caller-owned entry vector that Rust appends to through `append`.
#[repr(C)]
pub struct GufoSamplingOutput {
    pub context: *mut c_void,
    pub append: GufoSamplingAppendFn,
}

/// The grammar's verdict per token: `mask` when not null (bytes, zero
/// rejects; tokens past `mask_len` are rejected), otherwise `allows`.
#[repr(C)]
pub struct GufoSamplingAllowed {
    pub mask: *const u8,
    pub mask_len: usize,
    pub context: *mut c_void,
    pub allows: GufoSamplingAllowsFn,
}

impl Sink for &GufoSamplingOutput {
    /// Appends `entries` to the caller's vector; a callback that fails has
    /// recorded why for the caller.
    #[allow(unsafe_code)]
    fn append(&mut self, entries: &[GufoSamplingProbability]) -> Result<()> {
        let append = self.append.ok_or(Error::Internal)?;
        // SAFETY: the exported functions' contracts cover the callback, which
        // only reads `entries` during the call.
        if unsafe { append(self.context, entries.as_ptr(), entries.len()) } {
            Ok(())
        } else {
            Err(Error::OutOfMemory)
        }
    }
}

impl GufoSamplingOutput {
    fn write(&self, entries: &[GufoSamplingProbability]) -> Result<()> {
        Sink::append(&mut &*self, entries)
    }
}

/// `GufoSamplingAllowed` read as a mask or a callback.
struct Query<'a> {
    mask: Option<&'a [u8]>,
    context: *mut c_void,
    allows: GufoSamplingAllowsFn,
}

impl Allowed for Query<'_> {
    #[allow(unsafe_code)]
    fn allows(&mut self, token: u32) -> bool {
        match (self.mask, self.allows) {
            (Some(mask), _) => mask.get(token as usize).is_some_and(|&allowed| allowed != 0),
            // SAFETY: the exported functions' contracts cover the callback.
            (None, Some(allows)) => unsafe { allows(self.context, token) },
            (None, None) => false,
        }
    }
}

/// Runs `call` under a panic guard and returns its status.
fn status(call: impl FnOnce() -> Result<()>) -> GufoSamplingStatus {
    guard(GufoSamplingStatus::Internal, || match call() {
        Ok(()) => GufoSamplingStatus::Ok,
        Err(error) => error,
    })
}

/// A slice from a pointer and length; null only at length 0.
///
/// # Safety
/// As for `gufo_ffi::input`.
#[allow(unsafe_code)]
unsafe fn input<'a, T>(data: *const T, len: usize) -> Result<&'a [T]> {
    // SAFETY: forwarded to the caller.
    unsafe { gufo_ffi::input(data, len) }.ok_or(Error::Internal)
}

/// A logit row, whose indices become token IDs: at most `u32::MAX` logits.
///
/// # Safety
/// As for `gufo_ffi::input`.
#[allow(unsafe_code)]
unsafe fn row<'a>(logits: *const f32, len: usize) -> Result<&'a [f32]> {
    if len > u32::MAX as usize {
        return Err(Error::Internal);
    }
    // SAFETY: forwarded to the caller.
    unsafe { input(logits, len) }
}

/// A reference from a pointer that must not be null.
///
/// # Safety
/// `value` is null or valid for reads for the call.
#[allow(unsafe_code)]
unsafe fn get<'a, T>(value: *const T) -> Result<&'a T> {
    // SAFETY: forwarded to the caller.
    unsafe { value.as_ref() }.ok_or(Error::Internal)
}

/// A mutable reference from a pointer that must not be null.
///
/// # Safety
/// `value` is null or valid and unaliased for the call.
#[allow(unsafe_code)]
unsafe fn get_mut<'a, T>(value: *mut T) -> Result<&'a mut T> {
    // SAFETY: forwarded to the caller.
    unsafe { value.as_mut() }.ok_or(Error::Internal)
}

/// # Safety
/// `allowed` is null or valid for the call, with a mask of `mask_len` bytes
/// or a callback that may be called with its context.
#[allow(unsafe_code)]
unsafe fn query<'a>(allowed: *const GufoSamplingAllowed) -> Result<Query<'a>> {
    // SAFETY: forwarded to the caller.
    let allowed = unsafe { get(allowed) }?;
    let mask = if allowed.mask.is_null() {
        None
    } else {
        // SAFETY: forwarded to the caller.
        Some(unsafe { input(allowed.mask, allowed.mask_len) }?)
    };
    Ok(Query { mask, context: allowed.context, allows: allowed.allows })
}

/// Advances `*state` and returns its next value; 0 when `state` is null.
///
/// # Safety
/// `state` is null or points to a writable value.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_next_random(state: *mut u64) -> u64 {
    // SAFETY: the caller upholds the contract above.
    guard(0, || unsafe { state.as_mut() }.map_or(0, rng::next_random))
}

/// A uniform double in [0, 1) from the next value; 0 when `state` is null.
///
/// # Safety
/// `state` is null or points to a writable value.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_uniform(state: *mut u64) -> f64 {
    // SAFETY: the caller upholds the contract above.
    guard(0.0, || unsafe { state.as_mut() }.map_or(0.0, rng::uniform))
}

/// Writes the first token with the largest penalized logit to `*token`. A
/// mask (null for none) as long as the row removes tokens whose byte is 0.
///
/// # Safety
/// Every pointer is valid for its length (null only at length 0); `config`
/// and `token` are valid.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_greedy(
    config: *const GufoSamplingConfig,
    logits: *const f32,
    len: usize,
    penalties: *const GufoSamplingPenalty,
    penalty_count: usize,
    mask: *const u8,
    mask_len: usize,
    token: *mut u32,
) -> GufoSamplingStatus {
    status(|| {
        // SAFETY: the caller upholds the contract above for every pointer.
        let (config, logits, penalties, token) = unsafe {
            (get(config)?, row(logits, len)?, input(penalties, penalty_count)?, get_mut(token)?)
        };
        let mask = if mask.is_null() {
            None
        } else {
            // SAFETY: as above.
            let mask = unsafe { input(mask, mask_len) }?;
            Some(mask.get(..len).ok_or(Error::Internal)?)
        };
        *token = greedy::greedy(logits, config, penalties, mask)?;
        Ok(())
    })
}

/// Draws from the whole-row distribution (temperature and min-p only)
/// without materializing it. `rng_state` may be null when no draw is needed
/// (a single token keeps a non-zero probability); a draw then fails.
///
/// # Safety
/// As for `gufo_sampling_greedy`; `rng_state` is null or valid.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_sample_row(
    config: *const GufoSamplingConfig,
    logits: *const f32,
    len: usize,
    penalties: *const GufoSamplingPenalty,
    penalty_count: usize,
    rng_state: *mut u64,
    token: *mut u32,
) -> GufoSamplingStatus {
    status(|| {
        // SAFETY: the caller upholds the contract above for every pointer.
        let (config, logits, penalties, rng_state, token) = unsafe {
            (
                get(config)?,
                row(logits, len)?,
                input(penalties, penalty_count)?,
                rng_state.as_mut(),
                get_mut(token)?,
            )
        };
        *token = linear::sample_linear_row(logits, config, penalties, &mut rng::Draws(rng_state))?;
        Ok(())
    })
}

/// Appends the whole-row softmax weights (temperature and min-p only) of
/// every finite logit, in token order, to `out`, and writes their sum to
/// `*total`; normalize them with `gufo_sampling_normalize_total`.
///
/// # Safety
/// As for `gufo_sampling_greedy`; `out` is valid and its callback appends to
/// a vector that nothing else uses during the call; `total` is valid.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_linear_weights(
    config: *const GufoSamplingConfig,
    logits: *const f32,
    len: usize,
    penalties: *const GufoSamplingPenalty,
    penalty_count: usize,
    out: *const GufoSamplingOutput,
    total: *mut f64,
) -> GufoSamplingStatus {
    status(|| {
        // SAFETY: the caller upholds the contract above for every pointer.
        let (config, logits, penalties, mut out, total) = unsafe {
            (
                get(config)?,
                row(logits, len)?,
                input(penalties, penalty_count)?,
                get(out)?,
                get_mut(total)?,
            )
        };
        *total = linear::linear_weights(logits, config, penalties, &mut out)?;
        Ok(())
    })
}

/// Writes the normalized distribution after top-k or top-p selection and
/// the top-p and min-p filters, best first, to `out`.
///
/// # Safety
/// As for `gufo_sampling_linear_weights`, without `total`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_selected_distribution(
    config: *const GufoSamplingConfig,
    logits: *const f32,
    len: usize,
    penalties: *const GufoSamplingPenalty,
    penalty_count: usize,
    out: *const GufoSamplingOutput,
) -> GufoSamplingStatus {
    status(|| {
        // SAFETY: the caller upholds the contract above for every pointer.
        let (config, logits, penalties, out) = unsafe {
            (get(config)?, row(logits, len)?, input(penalties, penalty_count)?, get(out)?)
        };
        let mut candidates = selected::select_row(logits, config, penalties)?;
        let written = selected::normalize_selected(&mut candidates, config)
            .and_then(|()| out.write(&candidates));
        crate::scratch::give_candidates(candidates);
        written
    })
}

/// `gufo_sampling_selected_distribution` for top-k under a grammar, which
/// is queried only for tokens that could enter the top-k.
///
/// # Safety
/// As for `gufo_sampling_linear_weights`, without `total`; `allowed` is
/// valid, with a mask as long as the row or a callback that takes its
/// context.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_constrained_top_k(
    config: *const GufoSamplingConfig,
    logits: *const f32,
    len: usize,
    penalties: *const GufoSamplingPenalty,
    penalty_count: usize,
    allowed: *const GufoSamplingAllowed,
    out: *const GufoSamplingOutput,
) -> GufoSamplingStatus {
    status(|| {
        // SAFETY: the caller upholds the contract above for every pointer.
        let (config, logits, penalties, mut allowed, out) = unsafe {
            (
                get(config)?,
                row(logits, len)?,
                input(penalties, penalty_count)?,
                query(allowed)?,
                get(out)?,
            )
        };
        let candidates = constrained::constrained_top_k(logits, config, penalties, &mut allowed)?;
        out.write(&candidates)
    })
}

/// Writes the normalized top-k distribution of a complete candidate union.
///
/// # Safety
/// As for `gufo_sampling_linear_weights`, without `total`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_candidate_distribution(
    config: *const GufoSamplingConfig,
    candidates: *const GufoSamplingCandidate,
    len: usize,
    penalties: *const GufoSamplingPenalty,
    penalty_count: usize,
    out: *const GufoSamplingOutput,
) -> GufoSamplingStatus {
    status(|| {
        // SAFETY: the caller upholds the contract above for every pointer.
        let (config, candidates, penalties, out) = unsafe {
            (get(config)?, input(candidates, len)?, input(penalties, penalty_count)?, get(out)?)
        };
        out.write(&selected::from_candidates(candidates, config, penalties)?)
    })
}

/// The candidate distribution under a grammar. Sets `*proven` and writes
/// the distribution when the first `unpenalized_count` candidates prove the
/// full-row top-k; clears it otherwise.
///
/// # Safety
/// As for `gufo_sampling_constrained_top_k`; `unpenalized_count <= len`;
/// `proven` is valid.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_constrained_candidate_distribution(
    config: *const GufoSamplingConfig,
    candidates: *const GufoSamplingCandidate,
    len: usize,
    unpenalized_count: usize,
    vocabulary: usize,
    penalties: *const GufoSamplingPenalty,
    penalty_count: usize,
    allowed: *const GufoSamplingAllowed,
    proven: *mut bool,
    out: *const GufoSamplingOutput,
) -> GufoSamplingStatus {
    status(|| {
        // SAFETY: the caller upholds the contract above for `proven`.
        let proven = unsafe { get_mut(proven) }?;
        *proven = false;
        // SAFETY: the caller upholds the contract above for every pointer.
        let (config, candidates, penalties, mut allowed, out) = unsafe {
            (
                get(config)?,
                input(candidates, len)?,
                input(penalties, penalty_count)?,
                query(allowed)?,
                get(out)?,
            )
        };
        if unpenalized_count > candidates.len() {
            return Err(Error::Internal);
        }
        let found = selected::from_constrained_candidates(
            candidates,
            unpenalized_count,
            vocabulary,
            config,
            penalties,
            &mut allowed,
        )?;
        if let Some(found) = found {
            out.write(&found)?;
            *proven = true;
        }
        Ok(())
    })
}

/// Writes the reference distribution's filtered softmax weights, best
/// first; normalize them with `gufo_sampling_normalize`.
///
/// # Safety
/// As for `gufo_sampling_linear_weights`, without `total`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_build_distribution(
    config: *const GufoSamplingConfig,
    logits: *const f32,
    len: usize,
    penalties: *const GufoSamplingPenalty,
    penalty_count: usize,
    out: *const GufoSamplingOutput,
) -> GufoSamplingStatus {
    status(|| {
        // SAFETY: the caller upholds the contract above for every pointer.
        let (config, logits, penalties, out) = unsafe {
            (get(config)?, row(logits, len)?, input(penalties, penalty_count)?, get(out)?)
        };
        out.write(&build::build_distribution(logits, config, penalties)?)
    })
}

/// Validates and normalizes caller weights in place, drops zeros and sorts
/// the rest best first; `*kept` entries remain at the front.
///
/// # Safety
/// `entries` holds `len` writable entries (null only at 0); `kept` is valid.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_normalize(
    entries: *mut GufoSamplingProbability,
    len: usize,
    kept: *mut usize,
) -> GufoSamplingStatus {
    status(|| {
        // SAFETY: the caller upholds the contract above for every pointer.
        let (entries, kept) =
            unsafe { (gufo_ffi::output(entries, len).ok_or(Error::Internal)?, get_mut(kept)?) };
        *kept = draw::normalize(entries)?;
        Ok(())
    })
}

/// Divides every value by `total` and keeps the non-zero entries in order.
///
/// # Safety
/// As for `gufo_sampling_normalize`.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_normalize_total(
    entries: *mut GufoSamplingProbability,
    len: usize,
    total: f64,
    kept: *mut usize,
) -> GufoSamplingStatus {
    status(|| {
        // SAFETY: the caller upholds the contract above for every pointer.
        let (entries, kept) =
            unsafe { (gufo_ffi::output(entries, len).ok_or(Error::Internal)?, get_mut(kept)?) };
        *kept = draw::normalize_total(entries, total)?;
        Ok(())
    })
}

/// Draws a token from a normalized distribution. `rng_state` may be null
/// when no draw is needed (a single entry); a draw then fails.
///
/// # Safety
/// `entries` holds `len` entries (null only at 0); `rng_state` is null or
/// valid; `token` is valid.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_sample(
    entries: *const GufoSamplingProbability,
    len: usize,
    rng_state: *mut u64,
    token: *mut u32,
) -> GufoSamplingStatus {
    status(|| {
        // SAFETY: the caller upholds the contract above for every pointer.
        let (entries, rng_state, token) =
            unsafe { (input(entries, len)?, rng_state.as_mut(), get_mut(token)?) };
        *token = draw::sample(entries, &mut rng::Draws(rng_state))?;
        Ok(())
    })
}

/// Draws a token from the residual of a normalized distribution after a
/// sparse draft row.
///
/// # Safety
/// As for `gufo_sampling_sample`; `candidate_ids` and
/// `candidate_probabilities` hold their counts.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_sample_residual(
    entries: *const GufoSamplingProbability,
    len: usize,
    candidate_ids: *const u32,
    candidate_count: usize,
    candidate_probabilities: *const f32,
    probability_count: usize,
    rng_state: *mut u64,
    token: *mut u32,
) -> GufoSamplingStatus {
    status(|| {
        // SAFETY: the caller upholds the contract above for every pointer.
        let (entries, ids, probabilities, rng_state, token) = unsafe {
            (
                input(entries, len)?,
                input(candidate_ids, candidate_count)?,
                input(candidate_probabilities, probability_count)?,
                rng_state.as_mut(),
                get_mut(token)?,
            )
        };
        *token = draw::sample_residual(entries, ids, probabilities, &mut rng::Draws(rng_state))?;
        Ok(())
    })
}

/// Full-vocabulary log-softmax: the selected token to `*selected_out` and
/// the `min(count, len)` best tokens to `top`, their count to `*top_len`.
///
/// # Safety
/// `logits` holds `len` values; `top` holds `count` writable entries (null
/// only at 0); the other pointers are valid.
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_logprobs(
    logits: *const f32,
    len: usize,
    selected: u32,
    count: usize,
    selected_out: *mut GufoSamplingLogprob,
    top: *mut GufoSamplingLogprob,
    top_len: *mut usize,
) -> GufoSamplingStatus {
    status(|| {
        if count > logprobs::MAX_LOGPROBS {
            return Err(Error::LogprobSelection);
        }
        // SAFETY: the caller upholds the contract above for every pointer.
        let (logits, selected_out, top, top_len) = unsafe {
            (
                row(logits, len)?,
                get_mut(selected_out)?,
                gufo_ffi::output(top, count).ok_or(Error::Internal)?,
                get_mut(top_len)?,
            )
        };
        let (entry, size) = logprobs::collect_logprobs(logits, selected, top)?;
        *selected_out = entry;
        *top_len = size;
        Ok(())
    })
}

/// Sets the logits whose token's mask byte is 0 to -inf, in place. `ids`
/// (`len` of them, or none for a full row) names each logit's token.
///
/// # Safety
/// `logits` holds `len` writable values; the other pointers are valid for
/// their lengths (null only at 0).
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gufo_sampling_mask_logits(
    logits: *mut f32,
    len: usize,
    ids: *const u32,
    ids_len: usize,
    mask: *const u8,
    mask_len: usize,
) -> GufoSamplingStatus {
    status(|| {
        if len > u32::MAX as usize {
            return Err(Error::Internal);
        }
        // SAFETY: the caller upholds the contract above for every pointer.
        let (logits, ids, mask) = unsafe {
            (
                gufo_ffi::output(logits, len).ok_or(Error::Internal)?,
                input(ids, ids_len)?,
                input(mask, mask_len)?,
            )
        };
        if !ids.is_empty() && ids.len() != logits.len() {
            return Err(Error::Internal);
        }
        constrained::mask_logits(logits, ids, mask)
    })
}
