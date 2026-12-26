Seasonal transfer inputs

Copernicus Sentinel-2 L2A scenes via Microsoft Planetary Computer are listed in optical.csv. The fixed 2020 axes use UTM metres in the CRS specified by scripts/dam_transfer.py. Water offsets are relative to the fixed axis. Blank means unknown. The two tailings sites use mapped embankment segments, not an inferred waterline. The western Aktogay segment changed and is excluded from 2022 onward.

scripts/dam_banks.py samples B03 and B08 with SCL classes 4, 5 and 6. A retained offset requires two dry observations and no detected water in both the baseline and selected season. The 5 m sampling interval does not improve native resolution. These masks describe selected dates only.

Weather files contain daily ERA5 via Open-Meteo Archive at crop centres in UTC, degrees C, mm and m/s. Weather is contextual. Forecasts refit SBAS using only within-cutoff edges, conditional on seasonal preprocessing. Top 5 percent flags describe spatial ranks. Unconfirmed recurrence is not a verified false alarm or evidence of failure.
