# ⚙️ Instrukcja Ustawień i Konfiguracji Systemu

Szczegółowy opis wszystkich parametrów sterowania lotem, detekcji gestów, gestu awaryjnego, mostka OptiTrack oraz aplikacji `DroneTrack Studio 3D`.

---

## 📊 1. Hierarchia ładowania ustawień

Dla kontrolera lotu ([gesture_flight_controller.py](file:///Users/michalskoczylas/Documents/studia/thesis/nanocockpit/src/client/aideck_cpx_streamer/aideck_cpx_streamer/gesture_flight_controller.py)) obowiązuje jasna kolejność pierwszeństwa (od najsłabszego do najsilniejszego):

1. **Domyślny plik konfiguracji:** [flight_config.yaml](file:///Users/michalskoczylas/Documents/studia/thesis/nanocockpit/src/client/aideck_cpx_streamer/aideck_cpx_streamer/flight_config.yaml)
2. **Własny profil YAML:** podany przez `--config moj_profil.yaml`
3. **Flagi CLI** (w tym przekazane przez `launch_flight_system.py`) — nadpisują wartości z YAML
4. **Strojenie na żywo w oknie OpenCV:** klawisze `1`–`0` (zmieniają progi `resnet_conf`, `window_size`, `min_frames`, `cooldown_s`, `hold_timeout_s` w bieżącej sesji)

---

## 📄 2. Ustawienia kontrolera lotu (`flight_config.yaml`)

Wszystkie ustawienia kontrolera znajdują się w jednym pliku [flight_config.yaml](file:///Users/michalskoczylas/Documents/studia/thesis/nanocockpit/src/client/aideck_cpx_streamer/aideck_cpx_streamer/flight_config.yaml).

### 2.1 Sekcja `models` — Modele AI i wycinanie dłoni
| Klucz YAML | Domyślnie | Flaga CLI | Opis |
| :--- | :--- | :--- | :--- |
| `yolo_weights` | `"models/yolo_hand_detector_2026-11-04.pt"` | `--yolo-weights` | Ścieżka do detektora dłoni YOLO (względna lub bezwzględna) |
| `resnet_weights` | `"models/resnet_best_2026-11-04.torchscript.pt"` | `--resnet-weights` | Klasyfikator gestów ResNet (TorchScript lub `.pt`) |
| `resnet_binary_weights` | `null` | — | Opcjonalny model 2-klasowy dla `--mode binary` (`null` = używa `resnet_weights`) |
| `mode` | `"all"` | `--mode` | `"all"` (8 gestów) lub `"binary"` (`closehand`/`openhand`) |
| `device` | `"auto"` | `--device` | `"auto"` (wybiera MPS / CUDA / CPU), `"mps"`, `"cuda"`, `"cpu"` |
| `crop_padding_px` | `5` | — | Margines wokół wykrytej dłoni w pikselach — **zgodny z treningiem (`prepare_yolo_dataset.py`)** |

### 2.2 Sekcja `drone` — Dynamika i tryb sterowania Crazyflie
| Klucz YAML | Domyślnie | Flaga CLI | Opis |
| :--- | :--- | :--- | :--- |
| `uri` | `"radio://0/99/2M/E7E7E7E7E7"` | `--uri` (lub zmienna `CRAZYFLIE_URI`) | Adres radia Crazyradio PA |
| `control_mode` | `"continuous"` | `--control-mode` | `"continuous"` (płynny ruch bez przestojów) lub `"step"` (dyskretne kroki) |
| `default_height_m` | `0.50` | — | Wysokość zawisu po starcie `[m]` |
| `velocity_ms` | `0.15` | `--velocity` | Prędkość lotu `[m/s]` (ograniczona bezpiecznie do `0.05–1.0`) |
| `step_dist_m` | `0.20` | `--step-dist` | Długość pojedynczego kroku w trybie `"step"` `[m]` (`0.05–1.5`) |
| `hold_timeout_s` | `0.90` | `--hold-timeout` | Czas podtrzymania ruchu w trybie `"continuous"` bez kolejnej klatki gestu `[s]` |
| `post_takeoff_lock_s` | `0.80` | — | Blokada zwykłych gestów tuż po starcie `[s]` (chroni przed przypadkowym `forward` z gestu `openhand`) |

**Różnica między `continuous` a `step`:**
- **`continuous` (zalecany do płynnych torów):** pokazuje się gest np. `openhand`, dron płynnie leci do przodu z `velocity_ms` tak długo, jak co najmniej jedna klatka co `hold_timeout_s` podtrzymuje ten gest; zmiana na `closehand` natychmiast zatrzymuje w zawisie.
- **`step` (dyskretne kroki):** każda aktywacja wykonuje jeden odcinek `step_dist_m` i zatrzymuje drona w zawisie; podczas kroku (`is_busy`) inne gesty ruchu są ignorowane (poza gestem awaryjnym `land`).

### 2.3 Sekcja `gestures` — Mapowanie gest → akcja
Jedyne miejsce przypisania nazw gestów modelu (`openhand`, `closehand`, `shaka`, `left`, `right`, `v`, `dislike`, `ok`). Ustawienie `null` (lub `"none"` w CLI) wyłącza wyzwalanie danej akcji gestem.

| Akcja | Domyślny gest | Flaga CLI | Rola |
| :--- | :--- | :--- | :--- |
| `takeoff` | `"openhand"` | `--takeoff-gesture` | Start z ziemi (zawsze aktywny tylko na ziemi; nie koliduje z `forward`) |
| `land` | `"ok"` | `--land-gesture` | **GEST AWARYJNY** — natychmiastowe lądowanie; ma najwyższy priorytet przy konflikcie |
| `stop` | `"closehand"` | `--stop-gesture` | Zatrzymanie w miejscu i zawis (`HOVER`) |
| `forward` | `"openhand"` | — | Lot w przód (`+X` układu drona) |
| `back` | `"shaka"` | — | Lot w tył (`-X`) |
| `left` | `"left"` | — | Lot w lewo (`+Y`) |
| `right` | `"right"` | — | Lot w prawo (`-Y`) |
| `up` | `"v"` | — | Wznoszenie (`+Z`) |
| `down` | `"dislike"` | — | Opadanie (`-Z`) |

### 2.4 Sekcja `detection` — Okno przesuwne i czułość zwykłych gestów
| Klucz YAML | Domyślnie | Flaga CLI | Klawisz | Opis |
| :--- | :--- | :--- | :---: | :--- |
| `yolo_conf` | `0.35` | `--conf` | — | Minimalna pewność wykrycia dłoni przez YOLO (`0.05–0.99`) |
| `resnet_conf` | `0.40` | `--resnet-conf` | `1` / `2` | Minimalna pewność klasyfikacji gestu dla ruchów / `stop` / `takeoff` |
| `window_size` | `5` | `--window-size` | `3` / `4` | Długość okna przesuwnego `N` klatek (`1–30`) |
| `min_frames` | `3` | `--min-frames` | `5` / `6` | Minimalna liczba zgodnych klatek `M` w oknie `N` (`1..N`) |
| `cooldown_s` | `0.50` | `--cooldown` | `7` / `8` | Minimalny odstęp między kolejnymi aktywacjami `[s]` |

*Wskazówka:* Przy ~10 FPS z kamery AI-Deck okno `M=3 / N=5` oznacza reakcję po `~0.3 s` trzymania gestu, odrzucając pojedyncze błędne klatki oraz remisy (`REMIS`).

### 2.5 Sekcja `emergency` — Dedykowane ustawienia gestu awaryjnego (`land`)
Gest awaryjny jest oceniany **niezależnie i z wyższym priorytetem** niż zwykłe gesty ruchu w [gesture_window.py](file:///Users/michalskoczylas/Documents/studia/thesis/nanocockpit/src/client/aideck_cpx_streamer/aideck_cpx_streamer/flight_control/gesture_window.py):

| Klucz YAML | Domyślnie | Flaga CLI | Opis |
| :--- | :--- | :--- | :--- |
| `conf` | `0.40` | `--land-conf` | Osobny próg pewności ResNet wymagany do wyzwolenia lądowania awaryjnego |
| `min_frames` | `3` | `--land-min-frames` | Osobna liczba klatek w oknie `N` wymagana dla gestu `land` |
| `bypass_cooldown` | `true` | — | Gdy `true`, lądowanie omija `cooldown_s` zarówno w trybie `continuous`, jak i `step` |
| `bypass_post_takeoff_lock` | `true` | — | Gdy `true`, lądowanie działa od razu w powietrzu nawet w trakcie `post_takeoff_lock_s` |
| `bypass_pause` | `false` | — | Gdy `true`, gest `land` ląduje nawet podczas pauzy testowania okna (klawisz `p`) |
| `watchdog_timeout_s` | `2.0` | — | Failsafe: automatyczne lądowanie, gdy kamera AI-Deck nie wyśle klatki przez > `[s]` |

**Dwa sprawdzone warianty dla sekcji `emergency`:**
- **Szybsza reakcja awaryjna:** `min_frames: 2`, `conf: 0.45`, `bypass_cooldown: true`, `bypass_post_takeoff_lock: true`.
- **Ochrona przed przypadkowym wylądowaniem w trakcie testów:** `min_frames: 4`, `conf: 0.60`, `bypass_cooldown: true`.

### 2.6 Sekcje `video` i `telemetry`
- `video.aideck_host` (`"aideck.local"`, `-host`) i `video.aideck_port` (`5000`, `-port`).
- `telemetry.enabled` (`true`, wyłączane flagą `--no-telemetry`), `telemetry.host` (`"127.0.0.1"`, `--telemetry-host`), `telemetry.port` (`12112`, `--telemetry-port`).

---

## 🌉 3. Ustawienia mostka Live (`live_bridge.py`) i Launchera (`launch_flight_system.py`)

| Parametr CLI | Domyślnie | Skrypty | Opis |
| :--- | :--- | :--- | :--- |
| `--host` / `--port` | `127.0.0.1` / `8765` | oba | Adres serwera WWW i WebSocket (`/ws`) dla DroneTrack Studio |
| `--ot-port` | `12111` | oba (+ logger) | Port UDP odbierający pozycję z OptiTrack Motive |
| `--telemetry-port` | `12112` | wszystkie | Port UDP telemetrii kontrolera gestów |
| `--up-axis` | `z` | oba (+ logger) | Układ osi pionowej z OptiTracka: `z` (ENU Z-up) lub `y` (Motive Y-up) |
| `--body` | `""` (Auto) | oba | Nazwa Rigid Body w OptiTracku; puste = pierwszy aktywny obiekt |
| `--ws-hz` | `30.0` | oba | Odświeżanie strumienia WebSocket do przeglądarki (`5–60 Hz`) |
| `--demo` / `--demo-bridge` | wyłączone | bridge / launcher | Nadaje przykładowy lot `03.12` jako strumień OptiTrack Live |
| `--replay-csv` / `--rate-mult` | `""` / `1.0` | `live_bridge.py` | Odtwarzanie dowolnego pliku CSV z zadaną prędkością |
| `--sim` | wyłączone | `launch_flight_system.py` | Włącza razem `--demo-bridge`, `?demo_plan=1` w UI oraz `--dry-run --webcam` |
| `--with-logger` | wyłączone | `launch_flight_system.py` | Dodaje równoległy zapis logów CSV przez `optitrack_flight_logger.py` |

---

## 🎮 4. Ustawienia w aplikacji `DroneTrack Studio 3D`

Wszystkie ustawienia zgrupowano w zakładkach prawego panelu w [index.html](file:///Users/michalskoczylas/Documents/studia/thesis/nanocockpit/tools/course_designer/index.html):

1. **Zakładka `Klatka`:**
   - **Grubość maty (T):** `5–30 mm` (domyślnie `20 mm`; wpływa na model 3D, sprawdzanie prześwitów A* oraz eksport STEP).
   - **Wymiary klatki OptiTrack:** domyślnie `3.0 × 3.0 × 3.0 m`, strefa robocza `8 × 8 × 8` modułów `30 cm` (`2.4 × 2.4 × 2.4 m`).
   - **`Origin X / Y`:** przesunięcie środka klatki względem `(0, 0)` OptiTracka (przycisk **Dopasuj środek klatki do logów** w zakładce `Logi` ustawia je automatycznie).
2. **Zakładka `Trasa`:**
   - **Geometria:** `Płynna 3D` (Catmull-Rom) lub `Osiowa (Gesty)` (odcinki wzdłuż osi `X/Y/Z` z dokładną sekwencją komend `takeoff/forward/back/left/right/up/down/land`).
   - **Przód drona:** `+Y`, `+X`, `-Y`, `-X` — wyznacza mapowanie kierunków oraz stały kurs modelu drona w symulacji, odtwarzaniu (gdy log nie ma kolumny `yaw`) i trybie Demo Live.
   - **Gabaryt drona (A* 3D):** `Szer [cm]` (`15`), `Wys [cm]` (`7`), `Marg. [cm]` (`10`) — określa kolizje i automatyczne wyznaczanie bezkolizyjnej trasy.
3. **Zakładka `Wynik` (Gamifikacja `0–1000 pkt`):**
   - **Korytarz tolerancji (R):** suwak `5–50 cm` (domyślnie `15 cm`) — punktacja: **Dokładność (`0–350`) + Pokrycie trasy (`0–350`) + Czas (`0–300`)** (bez punktów za kolizje).
   - **Czas wzorcowy [s]:** pusty = `Auto` (wyliczany z planu i komend gestów), lub ręczny limit czasu.
4. **Zakładka `Live`:**
   - **Adres WS**, **Rigid Body**, **Oś pionowa OT (`Z-up` / `Y-up`)** wysyłane w locie do `live_bridge.py`.
   - **Wizualizacja:** ślad przelotu kolorowany wg korytarza, duch na najbliższym punkcie planu z linią odchyłki `Δ [cm]`, **Śledź drona kamerą**, oraz **⏺ Nagrywaj próbę / ⏹ Zakończ i oceń** + **💾 CSV**.

---

## 📦 5. Przykładowe profile YAML do skopiowania (`--config`)

Możesz zapisać osobny plik np. `profil_ostrozny.yaml` i uruchomić:
`python3 launch_flight_system.py --config profil_ostrozny.yaml`

```yaml
# profil_ostrozny.yaml — krótkie kroki, wyższy próg zwykłych gestów, szybki gest awaryjny
drone:
  control_mode: "step"
  velocity_ms: 0.12
  step_dist_m: 0.15

gestures:
  land: "closehand"        # lądowanie pięścią zamiast 'ok'
  stop: null               # wyłączone osobne stop (w step dron sam staje po kroku)

detection:
  resnet_conf: 0.55
  window_size: 5
  min_frames: 4

emergency:
  conf: 0.45
  min_frames: 2
  bypass_cooldown: true
  bypass_post_takeoff_lock: true
```
