//! This modules provide flags for the clauses and the literals. They are used during the propagation to set
//! various information

//  Inspired from @xgillard rsolve (https://www.github.com/xgillard/rsolve)

/// Flags that a clause can take
pub enum ClauseFlag {
    /// No flags
    Clear = 0,
    /// The clause is reachable from a clause whose implicant might be true
    TrueReachable = 1,
    /// The clause is reachable from a clause whose consequence might be false
    FalseReachable = 2,
}

#[derive(Clone, Copy)]
pub struct ClauseFlags(u8);

impl ClauseFlags {
    #[inline]
    pub fn new() -> Self {
        ClauseFlags(ClauseFlag::Clear as u8)
    }

    #[inline]
    pub fn set(&mut self, flag: ClauseFlag) {
        self.0 |= flag as u8;
    }

    #[inline]
    pub fn unset(&mut self, flag: ClauseFlag) {
        self.0 ^= flag as u8;
    }

    #[inline]
    pub fn clear(&mut self) {
        self.0 = ClauseFlag::Clear as u8;
    }

    #[inline]
    pub fn is_set(&self, flag: ClauseFlag) -> bool {
        self.0 & (flag as u8) != 0
    }

    #[inline]
    pub fn is_reachable(&self) -> bool {
        self.0 ^ (ClauseFlag::FalseReachable as u8 | ClauseFlag::TrueReachable as u8) == 0
    }
}

impl Default for ClauseFlags {
    fn default() -> Self {
        Self::new()
    }
}
