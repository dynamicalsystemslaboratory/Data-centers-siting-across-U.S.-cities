`mockfile_DC.py` produces a shapefile that is structurally identical to a
private datacenters dataset, containing no data from it.

The original file cannot be shared for legal reasons, but its structure (field names, types, widths, geometry type, CRS, feature count) is not the confidential part. This script reproduces the structure and invents everything else.

`mock_datacenters.shp` (plus `.shx`, `.dbf`, `.prj`, `.cpg`) —
4283 Point features, EPSG:4326, UTF-8, with these 15 fields:

| Field | Type | Notes |
| `name` | str:80 | Invented site name, e.g. `Quincy Campus D5` |
| `id` | int:18 | Sequential, 1..4283 |
| `company_na` | str:80 | Invented operator (truncation of `company_name`) |
| `company_id` | int:18 | Repeats across sites — 180 companies total |
| `stage` | str:80 | Operational / Under Construction / Planned / Announced / Decommissioned |
| `type` | str:80 | Colocation / Hyperscale / Enterprise / Edge / Wholesale |
| `latitude` | float:24.15 | Same value as the geometry Y |
| `longitude` | float:24.15 | Same value as the geometry X |
| `city` | str:80 | Real US city name |
| `whitespace` | int:18 | Usable floor area, arbitrary units |
| `building_s` | int:18 | Gross building area; always > `whitespace` |
| `power_mw` | float:24.15 | Derived from `whitespace` |
| `pue` | float:24.15 | 1.08–1.85, peaked at 1.42 |
| `year_opera` | int:18 | Consistent with `stage` |
| `State` | str:80 | Real US state, matching `city` |

Field names are kept exactly as the DBF reports them, including the 10-char
truncations (`company_na`, `building_s`, `year_opera`) and the odd capital in
`State`. Field order is preserved.

Not real, and not derived from the source data: every coordinate, every
site name, every company name and id, and every number.

Real: the city and state names, and the city-centre coordinates used as anchors. 

How coordinates are generated. For each record:

1. Pick a city (weighted — see below).
2. Draw a random displacement from that city's centre.
3. Reject and redraw if the point lands in water, up to 40 attempts.
4. If all 40 fail (a tight coastal city), draw once at 35% scale and accept.
5. Add `GLOBAL_OFFSET`, round to 15 decimals, write the same value into the
   geometry and into `latitude` / `longitude`.

So each point is a real city centre plus noise. 
`MARKET_WEIGHTS` (below) is the only part of the script that encodes an assumption about the real world, and those numbers are rough guesses at market activity, not measurements. They control how many synthetic records land in each city, so the output looks like a
plausible market distribution. 


Beyond matching types and widths, the mock preserves relationships that
downstream code often relies on, so it exercises the same paths the real data
would:

- `company_id` repeats — 180 operators across 4283 sites, skewed so a few
  large ones own many. 
- `building_s > whitespace` always.
- `power_mw` scales off `whitespace` at 140–260 W per unit.
- `year_opera` agrees with `stage`: operational sites are in the past,
  planned ones in the future.
- `city`, `State` and the geometry agree, so a spatial join against real
  state boundaries matches the attribute column.
- No duplicate coordinates; no point within 260 m of a city centre.
- every field is populated.

