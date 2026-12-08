# Data Dictionary

Dataset utama: `data/processed/imu_full_all_instances.csv`.

| Kolom | Deskripsi | Catatan |
|---|---|---|
| `flight_id` | Identitas log/penerbangan | Saat ini `flight_01` |
| `timestamp_us` | Timestamp DataFlash dalam mikrodetik | Clock log, bukan waktu kalender |
| `time_seconds_from_log_start` | Detik sejak timestamp IMU pertama | Waktu relatif log |
| `imu_instance` | Indeks instance IMU | Nilai 0 dan 1; stream paralel |
| `gyr_x/y/z` | Komponen gyroscope | Nilai mentah sesuai record DataFlash; pastikan unit sebelum publikasi |
| `acc_x/y/z` | Komponen accelerometer | Nilai mentah sesuai record DataFlash; pastikan unit sebelum publikasi |
| `mode_num` | Kode numerik mode ArduPlane | Diambil dari event MODE terakhir |
| `mode_label` | Nama mode | FBWA, AUTO, RTL, UNKNOWN |
| `is_armed` | Status ARM | Forward-fill dari `ARM.ArmState` |
| `is_flying_stat` | Status `STAT.isFlying` | Indikator firmware, bukan ground truth kontak tanah |
| `flight_period` | Kategori interval ARM | DISARMED, ARMED_OTHER_PERIOD, FOCUS_FLIGHT_ARMED |
| `critical_window` | Penanda jendela kejadian | OUTSIDE_CRITICAL_WINDOWS, PRE_TAKEOFF_10S, TAKEOFF_EVENT_WINDOW, AIRBORNE_WINDOW, POST_TOUCHDOWN_10S |
| `is_focus_flight` | Penanda interval ARM fokus | 1 untuk interval yang berisi pesan takeoff terpilih |
| `gyro_magnitude` | Magnitudo Euclidean 3-axis gyro | Turunan: sqrt(gyr_x² + gyr_y² + gyr_z²) |
| `accel_magnitude` | Magnitudo Euclidean 3-axis accelerometer | Turunan: sqrt(acc_x² + acc_y² + acc_z²) |

## Event tables

- `data/interim/mode_events.csv`: transisi mode (TimeUS, Mode, ModeNum, Rsn).
- `data/interim/arm_events.csv`: perubahan status ARM.
- `data/interim/flight_status_events.csv`: record STAT, termasuk `isFlying`.
- `data/interim/messages.csv`: pesan MSG dari log.
- `data/interim/armed_intervals.csv`: interval ARM aktif hasil pembacaan ARM.
- `data/interim/event_anchors_flight01.csv`: anchor takeoff, transisi isFlying, kandidat touchdown, dan disarm.

## Target model

`mode_label` adalah target. `critical_window`, `flight_period`, `is_armed`, dan `is_flying_stat` hanya membantu segmentasi/analisis dan tidak dimasukkan sebagai fitur baseline agar label tidak bocor melalui atribut status.
