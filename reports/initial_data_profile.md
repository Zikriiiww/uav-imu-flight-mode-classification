# Profil Awal Dataset IMU

Dokumen ini merangkum hasil audit deskriptif dari file BIN yang disediakan. Semua nilai sensor di bawah adalah nilai yang tersimpan di log; satuan/skala fisik perlu dikonfirmasi dari metadata firmware sebelum interpretasi kuantitatif final.

## Ringkasan dataset

- Total record IMU dua instance: **35,884**.
- Instance 0: **17,942**; instance 1: **17,942**.
- Record tanpa duplikasi seluruh baris: **0** duplikasi.
- Unique timestamp: **17,942**; setiap timestamp berpasangan dengan instance 0 dan 1 pada log ini.
- Missing `mode_num`: **138** baris, konsisten dengan label `UNKNOWN` sebelum event MODE pertama.

## Distribusi mode keseluruhan

| Mode | Record |
|---|---:|
| FBWA | 34,472 |
| AUTO | 1,162 |
| UNKNOWN | 138 |
| RTL | 112 |

## Statistik deskriptif instance 0

| Fitur | Count | Mean | Std | Min | Median | Max |
|---|---:|---:|---:|---:|---:|---:|
| gyr_x | 17,942 | 0.009273 | 0.305728 | -2.717469 | 0.010408 | 3.631797 |
| gyr_y | 17,942 | 0.016696 | 0.207824 | -1.775525 | 0.002731 | 1.570026 |
| gyr_z | 17,942 | 0.004908 | 0.263973 | -6.392050 | 0.006663 | 1.950086 |
| acc_x | 17,942 | 0.460012 | 2.703556 | -153.993454 | 0.545820 | 35.691994 |
| acc_y | 17,942 | -0.053316 | 1.364609 | -48.092697 | 0.060368 | 66.852127 |
| acc_z | 17,942 | -9.602529 | 2.644364 | -73.245918 | -9.718555 | 42.387783 |
| gyro_magnitude | 17,942 | 0.277134 | 0.360449 | 0.002089 | 0.147149 | 6.771626 |
| accel_magnitude | 17,942 | 10.041267 | 2.785597 | 0.719684 | 9.795392 | 164.964093 |

## Statistik magnitudo menurut jendela kejadian (instance 0)

| Window | Count | Mean gyro magnitude | Mean accel magnitude | Std accel magnitude |
|---|---:|---:|---:|---:|
| AIRBORNE_WINDOW | 2,190 | 0.680943 | 11.194136 | 7.235339 |
| POST_TOUCHDOWN_10S | 500 | 0.012964 | 9.787775 | 0.010816 |
| PRE_TAKEOFF_10S | 500 | 0.039849 | 9.803040 | 0.087994 |
| TAKEOFF_EVENT_WINDOW | 83 | 0.409322 | 10.857344 | 1.928226 |

## Interpretasi dan batasan

- FBWA merupakan kelas dominan pada keseluruhan log, sehingga distribusi label tidak seimbang.
- Dalam interval fokus instance 0 terdapat 3.225 record FBWA dan 315 AUTO; RTL tidak muncul pada interval ini.
- Perbandingan magnitudo di tiap window bersifat deskriptif; nilai magnitudo sendiri tidak otomatis membuktikan takeoff atau touchdown.
- Touchdown ditandai sementara oleh perubahan `STAT.isFlying` dari 1 ke 0. Validasi dengan sumber independen tetap diperlukan.
- Dataset terdiri dari satu file log. Evaluasi generalisasi membutuhkan penerbangan independen tambahan.
