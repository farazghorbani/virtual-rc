# Specimen & Measurement Summary Statistics (Italian Clays Archive)

- **Total Points:** 2863 (`D_is_measured == True`: 2673, backfilled: 190)
- **Unique Specimens:** 164 (6 raw specimens dropped: 5 missing `PI`, 1 missing `D`)
- **Unique Geological Sites:** 55 (unique boreholes: 86)
- **USCS Classification Counts (Specimens):** {'CL': 101, 'CH': 51, 'MH-OH': 3, 'SC': 2, 'CL-ML': 2, 'CL-CH': 2, 'CH-CL': 1, 'ML-OL': 1, 'OH': 1}
- **Test Type Counts (Specimens):** {'RC': 126, 'CTSRC': 38}

| Variable | Level | Count | Min | P05 | Median | Mean | Std | P95 | Max |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Density_Mg_m3 | Specimen (N=164) | 164 | 1.296 | 1.783 | 2.016 | 1.998 | 0.1354 | 2.171 | 2.23 |
| Void_Ratio | Specimen (N=164) | 164 | 0.4 | 0.4361 | 0.6289 | 0.6736 | 0.2597 | 1.077 | 2.456 |
| PI_pct | Specimen (N=164) | 164 | 4 | 10 | 24 | 24.96 | 11.08 | 41.85 | 84 |
| LL_pct | Specimen (N=164) | 164 | 24 | 29 | 45 | 47.42 | 16.69 | 70.85 | 164 |
| Water_Content_pct | Specimen (N=164) | 164 | 14.08 | 18.18 | 25.53 | 27.87 | 12.61 | 44.62 | 129.8 |
| OCR | Specimen (N=164) | 164 | 1 | 1 | 1 | 1.968 | 1.689 | 5.5 | 9.4 |
| Confining_Pressure_kPa | Specimen (N=164) | 164 | 40 | 61.5 | 190 | 214.7 | 126.2 | 450 | 600 |
| Gmax_MPa (first3_max) | Specimen (N=164) | 164 | 20.94 | 40.9 | 86.85 | 97.73 | 52.62 | 210.2 | 292 |
| Gmax_MPa (first_valid_reading) | Specimen (N=164) | 164 | 20.93 | 40.89 | 86.85 | 97.68 | 52.58 | 210.2 | 292 |
| Points_per_Specimen | Specimen (N=164) | 164 | 8 | 12 | 17 | 17.46 | 3.23 | 23 | 25 |
| Shear_Strain_pct | Point (N=2863) | 2863 | 1.9e-05 | 0.000107 | 0.004815 | 0.03738 | 0.08191 | 0.2113 | 0.6055 |
| Shear_Modulus_MPa | Point (N=2863) | 2863 | 5.646 | 18.54 | 70.08 | 83.15 | 53.38 | 198.8 | 292 |
| G_Gmax (first3_max) | Point (N=2863) | 2863 | 0.08664 | 0.2502 | 0.9748 | 0.8301 | 0.2497 | 1 | 1 |
| G_Gmax (first_valid_reading) | Point (N=2863) | 2863 | 0.08665 | 0.2503 | 0.9755 | 0.8304 | 0.2498 | 1 | 1 |
| Damping_Ratio_pct (measured) | Point (N=2673) | 2673 | 0.9112 | 1.482 | 3.254 | 4.802 | 3.855 | 13.8 | 22.58 |
| Damping_Ratio_pct (backfilled) | Point (N=190) | 190 | 0.9576 | 1.273 | 2.442 | 2.625 | 1.205 | 4.379 | 12.1 |
