// SPDX-License-Identifier: Apache-2.0

import left as l; import right as r;
pub type Either = (l::Packet, r::Packet)[2];
pub type Forward = l::Visible;
pub type Input = r::Source;
