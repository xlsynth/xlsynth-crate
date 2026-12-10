// SPDX-License-Identifier: Apache-2.0
import stitch;
type Bank = stitch::Enable<bool>;
fn pipe_cycle0(x: bool) -> Bank { Bank { enabled: false, data: x } }
fn pipe_cycle1(bank: Bank) -> bool { bank.data }
