# 🚀 Instrukcja Uruchamiania Systemu Lotu Crazyflie

Kompletny przewodnik uruchomienia całego ekosystemu: **sterowania gestami (AI-Deck + Crazyradio)**, **podglądu 3D na żywo z OptiTrack (`DroneTrack Studio`)**, **rejestracji logów CSV** oraz **analizy po locie**.

---

## 📋 1. Wymagania i instalacja (pierwsze uruchomienie / drugi komputer)

### 1.1 Pobranie repozytorium wraz z submodułem `tools/course_designer`

Aplikacja 3D i mostek OptiTrack znajdują się w osobnym submodule Gita (`tools/course_designer`).

**Nowe klonowanie:**
```bash
git clone --recurse-submodules https://github.com/michal-skoczylas/nanocockpit.git
cd nanocockpit
```

**Aktualizacja istniejącego klonu (na drugim komputerze):**
```bash
cd nanocockpit
git pull
git submodule update --init --recursive
```

### 1.2 Środowisko Python (`venv`) i modele AI

Zintegrowany launcher automatycznie wykrywa środowisko `nanocockpit/venv/bin/python`, więc po instalacji nie trzeba nawet ręcznie aktywować `venv` przed każdym uruchomieniem.

```bash
source venv/bin/activate
pip install -r requirements.txt aiohttp pyyaml
pip install -e src/client/aideck_cpx_streamer
```

Upewnij się, że wagi modeli AI istnieją w katalogu `src/client/aideck_cpx_streamer/models/`:
- `yolo_hand_detector_2026-11-04.pt`
- `resnet_best_2026-11-04.torchscript.pt`

*(Domyślne ścieżki w `flight_config.yaml` są względne wobec pakietu, więc działają na każdym komputerze bez zmiany kodu.)*

---

## 🌐 2. Architektura i porty sieciowe

```mermaid
flowchart LR
    AIDeck["Kamera AI-Deck\n(TCP :5000)"] --> Ctrl["Kontroler gestów\ngesture_flight_controller.py"]
    Ctrl -->|"CRTP Radio"| CF["Crazyflie 2.1"]
    Ctrl -->|"UDP JSON :12112\n(SO_REUSEPORT)"| Bridge["Mostek Live 3D\nlive_bridge.py"]
    Ctrl -->|"UDP JSON :12112\n(SO_REUSEPORT)"| Logger["Rejestrator CSV\noptitrack_flight_logger.py"]
    OT["OptiTrack Motive\n(UDP JSON :12111)"] -->|"SO_REUSEPORT"| Bridge
    OT -->|"SO_REUSEPORT"| Logger
    Bridge <-->|"HTTP + WebSocket :8765"| UI["DroneTrack Studio 3D\n(Przeglądarka)"]
```

| Komponent | Protokół / Port | Uwagi |
| :--- | :--- | :--- |
| **Kamera AI-Deck** | TCP `aideck.local:5000` | Komputer musi być w sieci Wi-Fi AI-Decka (chyba że używasz `--webcam` / `--video`) |
| **Crazyradio PA** | USB (`radio://0/99/2M/E7E7E7E7E7`) | Skonfigurowane w `flight_config.yaml` pod `drone.uri` |
| **OptiTrack** | UDP `:12111` | Opcja `SO_REUSEPORT` pozwala słuchać jednocześnie mostkowi i loggerowi |
| **Telemetria gestów** | UDP `127.0.0.1:12112` | Wysyła stan lotu, komendę, gest, pewność i baterię |
| **DroneTrack Live UI** | HTTP + WS `127.0.0.1:8765` | Serwuje `tools/course_designer/index.html` i strumień `/ws` |

---

## ⚡ 3. Uruchamianie jednym poleceniem (`launch_flight_system.py`)

W katalogu głównym `nanocockpit/` znajduje się nadrzędny launcher w stylu ROS (`ros2 launch`), który odpala cały system w jednej konsoli z kolorowymi prefiksami logów (`[BRIDGE]`, `[CONTROLLER]`, `[LOGGER]`, `[LAUNCH]`):

```bash
cd /Users/michalskoczylas/Documents/studia/thesis/nanocockpit
```

### 3.1 Pełny tryb laboratoryjny (OptiTrack + Logger CSV + Crazyflie + Podgląd Live 3D)
```bash
python3 launch_flight_system.py
```
Co dzieje się automatycznie:
1. Startuje `[BRIDGE]` (`live_bridge.py`) i czeka, aż serwer HTTP będzie gotowy.
2. Startuje `[LOGGER]` (`optitrack_flight_logger.py`), który automatycznie zapisuje pełny lot (`100–200 Hz`) do `tools/tracking/flight_logs/flight_session_*.csv`.
3. Otwiera się przeglądarka pod `http://127.0.0.1:8765/?live=1`, od razu przełącza się na zakładkę **Live** i łączy przez WebSocket.
4. Startuje `[CONTROLLER]` (`gesture_flight_controller.py`) z oknem podglądu kamery drona oraz automatycznym logiem klatek AI (`tools/tracking/flight_logs/controller_session_*.csv`).

### 3.2 Wyłączanie automatycznego zapisu logów (opcjonalne)
```bash
python3 launch_flight_system.py --no-logger          # Bez rejestratora CSV OptiTrack
python3 launch_flight_system.py --no-log-csv         # Bez logu CSV klatek kontrolera
```
Dla zachowania wstecznej zgodności nadal działa też `--with-logger` (np. żeby wymusić logger także w trybie `--sim`).

### 3.3 Tryb testowy przy biurku (`--sim` — bez drona i bez OptiTracka)
```bash
python3 launch_flight_system.py --sim
```
Automatycznie ustawia:
- `--demo` na `[BRIDGE]` (odtwarza przykładowy lot z `03.12` jako strumień OptiTrack Live),
- `?live=1&demo_plan=1` w przeglądarce (ładuje pasującą trasę porównawczą i korytarz tolerancji 3D),
- `--dry-run --webcam` na `[CONTROLLER]` (kamera laptopa + pełna maszyna stanów bez drona + auto CSV klatek),
- bez `[LOGGER]` (można go włączyć przez `--sim --with-logger`).

### 3.4 Przydatne warianty launchera
```bash
# Tylko podgląd Live + Logger (np. gdy sterujesz z innego terminala lub ręcznie)
python3 launch_flight_system.py --no-controller

# Motive z osią Y w pionie oraz nadpisanie gestu awaryjnego
python3 launch_flight_system.py --up-axis y --land-conf 0.50 --land-min-frames 2

# Przekazanie dodatkowych flag prosto do kontrolera (po '--')
python3 launch_flight_system.py --sim -- --record sesja.mp4 --log-csv moje_okna.csv

# Podgląd wygenerowanych poleceń bez uruchamiania procesów
python3 launch_flight_system.py --dry-print
```

### 3.5 Bezpieczne wyłączanie systemu
Wciśnij `Ctrl+C` w terminalu launchera (albo zamknij kontroler klawiszem `q` / `ESC` w oknie wideo). Launcher zamyka węzły **w bezpiecznej kolejności**:
1. Wysyła `SIGINT` do `[CONTROLLER]` i czeka do `10 s`, aż Crazyflie wyląduje przez `MotionCommander`.
2. Wysyła `SIGINT` do `[LOGGER]` i czeka na zapis pliku CSV/JSON.
3. Zamyka `[BRIDGE]`.

---

## 🛠️ 4. Uruchamianie ręczne (osobne terminale)

Gdy chcesz uruchamiać każdy element osobno (kolejność uruchomienia dowolna — gniazda UDP nie gryzą się):

1. **Mostek i UI 3D na żywo:**
   ```bash
   cd nanocockpit/tools/course_designer
   python3 live_bridge.py --open
   # Poza laboratorium (symulacja lotu 03.12):
   python3 live_bridge.py --demo --open
   ```
2. **Rejestrator CSV OptiTrack (opcjonalnie):**
   ```bash
   cd nanocockpit/tools/tracking
   python3 optitrack_flight_logger.py
   ```
3. **Kontroler lotu gestami:**
   ```bash
   cd nanocockpit/src/client/aideck_cpx_streamer/aideck_cpx_streamer
   python3 gesture_flight_controller.py
   # Test offline kamerką laptopa:
   python3 gesture_flight_controller.py --dry-run --webcam
   ```
4. **Sama diagnostyka wizji (YOLO + ResNet, bez maszyny stanów drona):**
   ```bash
   cd nanocockpit/src/client/aideck_cpx_streamer
   python3 -m aideck_cpx_streamer.gesture_detector_viewer --source webcam --mode all
   ```
5. **Symulator pakietów UDP OptiTrack z nagrania (do testów bez Motive):**
   ```bash
   cd nanocockpit/tools/tracking
   python3 dummy_optitrack_replay.py --host 127.0.0.1 --port 12111 --rate 100
   ```

---

## 🛫 5. Procedura testu lotu w laboratorium (krok po kroku)

1. **Przygotowanie fizyczne:**
   - Uruchom Motive i sprawdź, czy obiekt Crazyflie (Rigid Body) jest widoczny i nadaje UDP na port `12111`.
   - Połóż drona na środku areny (np. `(0, 0)`), podłącz Crazyradio PA i włącz zasilanie drona (oraz AI-Decka, jeśli używasz kamery pokładowej).
2. **Start oprogramowania:**
   - Uruchom `python3 launch_flight_system.py --with-logger`.
   - W przeglądarce (`DroneTrack Studio`) zaprojektuj lub wybierz preset toru przeszkód i trasę (zakładka **Trasa**).
   - W zakładce **Live** sprawdź zielony status `LIVE ... Hz` oraz w razie potrzeby kliknij **⏺ Nagrywaj próbę**, żeby ocenić ten konkretny przelot w systemie punktacji.
3. **Start drona i sterowanie:**
   - Gdy w konsoli pojawi się `🟢 [Crazyflie] Połączono...`, pokaż gest startu (`openhand`) albo wciśnij klawisz **`t`** w oknie wideo.
   - Dron wzniesie się na `0.50 m` i po chwili przejdzie w `ZAWIS (HOVER) - Gotowy na gesty`.
   - Steruj gestami; w oknie 3D zobaczysz pozycję drona **LIVE**, wysokość nad podłogą, aktualnego ducha na planie i ewentualne alerty bliskości mat piankowych.
4. **Lądowanie i ocena:**
   - Pokaż gest awaryjnego lądowania (`ok`) albo wciśnij klawisz **`l`** w oknie wideo (awaryjnie również `q` / `ESC` / `Ctrl+C`).
   - W przeglądarce kliknij **⏹ Zakończ i oceń** — próba trafi do zakładki **Wynik** (`0–1000 pkt`, ranga `S/A/B/C/D`), a przycisk **💾 CSV** pobierze log. Możesz też wczytać nagrania w zakładce **Logi** i użyć **▶ Odtwórz oba** (`LOT` vs `DUCH`).
5. **Wykresy po locie (`plot_flight_data.py`):**
   ```bash
   cd nanocockpit/tools/tracking
   python3 plot_flight_data.py --step ../course_designer/courses/twoj_tor.stp --open
   ```

---

## ⌨️ 6. Skróty klawiszowe

### Okno wideo kontrolera (`OpenCV`)
| Klawisz | Działanie |
| :---: | :--- |
| `t` | Start drona z ziemi (alternatywa dla gestu `openhand`) |
| `l` | Natychmiastowe lądowanie (wysyła akcję `"land"`) |
| `p` | Pauza wysyłania komend ruchu do drona (dron zawisa; test samego okna przesuwnego) |
| `r` | Reset bufora okna przesuwnego |
| `1` / `2` | Próg pewności ResNet (`-5%` / `+5%`) |
| `3` / `4` | Rozmiar okna `N` (`-1` / `+1`) |
| `5` / `6` | Minimalna liczba klatek `M` (`-1` / `+1`) |
| `7` / `8` | Cooldown aktywacji (`-0.1 s` / `+0.1 s`) |
| `9` / `0` | Czas podtrzymania `Hold` w trybie `continuous` (`-0.1 s` / `+0.1 s`) |
| `q` / `ESC` | Bezpieczne zakończenie kontrolera (i reszty systemu w launcherze) |

### Scena 3D w `DroneTrack Studio`
| Klawisz / Mysz | Działanie |
| :---: | :--- |
| `1` – `5` | Narzędzia budowania mat (`Mata`, `Słupek`, `Narożnik`, `Bramka`, `Ścianka`) |
| `6` / `V` | Zaznacz i przesuwaj całe bryły (LPM drag w `XY`, `Shift+LPM` / `Q` / `E` w `Z`, `R` obrót 90°) |
| `X` / `C` | Gumka / Malowanie kolorem |
| `Q` / `E` | Zmiana piętra `Z` (lub wysokości zaznaczonego punktu trasy) |
| `Ctrl+Z` / `Ctrl+Y` | Cofnij / Ponów |

---

## 🩺 7. Rozwiązywanie typowych problemów

- **`ModuleNotFoundError: No module named 'cflib'` lub `'aiohttp'`:** uruchamiaj przez `launch_flight_system.py` (sam używa `venv/bin/python`) albo wykonaj `source venv/bin/activate`.
- **Pusty katalog `tools/course_designer` na drugim komputerze:** uruchom `git submodule update --init --recursive`.
- **Dron w `Live` leci „bokiem” / odwrócona oś góra-dół:** sprawdź ustawienie `Oś pionowa OT` (`Z-up` vs `Y-up`) w zakładce **Live** albo uruchom z flagą `--up-axis y`.
- **W przeglądarce widać `OT brak` mimo uruchomionego Motive:** sprawdź, czy Motive nadaje UDP na port `12111` (ew. zmień `--ot-port`) oraz czy macOS/firewall nie blokuje ruchu UDP przychodzącego do Pythona.
- **Brak obrazu z AI-Decka (`TCP :5000`):** sprawdź połączenie Wi-Fi z dronem i ping do `aideck.local`; do testów bez kamery drona użyj `--webcam` lub `--sim`.
