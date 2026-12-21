NRLMSISE-00 numerical core adapted from Brahe 1.7.0, MIT licensed.
Source: https://github.com/duncaneddy/brahe/tree/v1.7.0/src/earth_models

The upstream high-level geodetic, epoch, and global space-weather interfaces
were omitted. OEL supplies its own validated coordinates, time, and weather
inputs. The numerical model and published coefficient tables are preserved.
See LICENSE.md for the required copyright and permission notice.

OEL selects its fixed switches once, shares observer geometry within one
model evaluation, and reuses seasonal phases and magnetic transforms only
for matching day-of-year and Ap history bits. The model still computes all
species and the total density for each supplied state.
