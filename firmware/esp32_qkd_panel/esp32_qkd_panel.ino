/*
 * Hardware-Assisted BB84 Quantum Key Distribution Simulator
 * ESP32 DevKit V1 Control & Telemetry Panel Firmware
 *
 * Libraries (install via Arduino IDE Library Manager):
 *   - Adafruit GFX Library
 *   - Adafruit SSD1306
 *   - ArduinoJson (v6 or v7)
 *
 * Exact GPIO Pin Mapping (3.3 V logic):
 *   OLED I2C: SDA = GPIO 21, SCL = GPIO 22
 *   Buttons (INPUT_PULLUP, active LOW):
 *     RUN   = GPIO 18
 *     EVE   = GPIO 19
 *     RESET = GPIO 23
 *   LEDs (with current-limiting series resistors):
 *     Green  (Ready / ACCEPT)   = GPIO 25
 *     Red    (Alert / ABORT)    = GPIO 26
 *     Yellow (Processing/REVIEW)= GPIO 27
 *   Active Buzzer:
 *     BUZZER = GPIO 32 (triggers only on ABORT/ALERT status)
 */

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <ArduinoJson.h>

// OLED Display Configuration
#define SCREEN_WIDTH 128
#define SCREEN_HEIGHT 64
#define OLED_RESET -1
#define OLED_I2C_ADDR 0x3C
#define OLED_SDA_PIN 21
#define OLED_SCL_PIN 22

// Push Buttons (INPUT_PULLUP: pressed == LOW)
#define BTN_RUN_PIN 18
#define BTN_EVE_PIN 19
#define BTN_RESET_PIN 23

// Status LEDs
#define LED_GREEN_PIN 25
#define LED_RED_PIN 26
#define LED_YELLOW_PIN 27

// Active Buzzer
#define BUZZER_PIN 32

// Protocol & Timing Constants
#define SERIAL_BAUD 115200
#define DEBOUNCE_MS 45
#define RESPONSE_TIMEOUT_MS 5000
#define DEFAULT_N_BITS 1000
#define SERIAL_RX_BUFFER_SIZE 512

Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);

struct DebouncedButton {
  uint8_t pin;
  int lastReading;
  int stableState;
  unsigned long lastDebounceTime;
};

DebouncedButton btnRun   = {BTN_RUN_PIN, HIGH, HIGH, 0};
DebouncedButton btnEve   = {BTN_EVE_PIN, HIGH, HIGH, 0};
DebouncedButton btnReset = {BTN_RESET_PIN, HIGH, HIGH, 0};

// Panel State
bool eveEnabled = false;
bool awaitingResponse = false;
unsigned long runSentTimestamp = 0;

String currentStatus = "READY";
String lastQberDisplay = "--";
int lastSifted = 0;
int lastErrors = 0;

char rxBuffer[SERIAL_RX_BUFFER_SIZE];
size_t rxIndex = 0;

void setIndicators(bool greenOn, bool redOn, bool yellowOn) {
  digitalWrite(LED_GREEN_PIN, greenOn ? HIGH : LOW);
  digitalWrite(LED_RED_PIN, redOn ? HIGH : LOW);
  digitalWrite(LED_YELLOW_PIN, yellowOn ? HIGH : LOW);
}

void triggerAlertBuzzer() {
  for (int i = 0; i < 2; i++) {
    digitalWrite(BUZZER_PIN, HIGH);
    delay(140);
    digitalWrite(BUZZER_PIN, LOW);
    if (i == 0) {
      delay(90);
    }
  }
}

void renderOled() {
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);

  display.setCursor(0, 0);
  display.println(F("BB84 QKD HARDWARE"));
  display.drawLine(0, 10, SCREEN_WIDTH - 1, 10, SSD1306_WHITE);

  display.setCursor(0, 15);
  display.print(F("Mode  : "));
  display.println(eveEnabled ? F("EVE ON (100%)") : F("EVE OFF"));

  display.setCursor(0, 27);
  display.print(F("QBER  : "));
  display.println(lastQberDisplay);

  display.setCursor(0, 39);
  display.print(F("Status: "));
  display.println(currentStatus);

  display.setCursor(0, 52);
  if (awaitingResponse) {
    display.print(F("Waiting for PC..."));
  } else if (lastSifted > 0) {
    display.print(F("Sift:"));
    display.print(lastSifted);
    display.print(F(" Err:"));
    display.print(lastErrors);
  } else {
    display.print(F("RUN:18 EVE:19 RST:23"));
  }

  display.display();
}

bool readButtonPressed(DebouncedButton &btn) {
  int reading = digitalRead(btn.pin);
  if (reading != btn.lastReading) {
    btn.lastDebounceTime = millis();
  }
  btn.lastReading = reading;

  if ((millis() - btn.lastDebounceTime) > DEBOUNCE_MS) {
    if (reading != btn.stableState) {
      btn.stableState = reading;
      if (btn.stableState == LOW) {
        return true;
      }
    }
  }
  return false;
}

void sendRunCommand() {
  awaitingResponse = true;
  runSentTimestamp = millis();
  currentStatus = "RUNNING";
  lastQberDisplay = "...";
  setIndicators(false, false, true);
  digitalWrite(BUZZER_PIN, LOW);
  renderOled();

#if ARDUINOJSON_VERSION_MAJOR >= 7
  JsonDocument doc;
#else
  StaticJsonDocument<256> doc;
#endif
  doc["cmd"] = "RUN";
  doc["eve"] = eveEnabled;
  doc["intercept_fraction"] = eveEnabled ? 1.0 : 0.0;
  doc["n_bits"] = DEFAULT_N_BITS;

  serializeJson(doc, Serial);
  Serial.print('\n');
}

void sendSimpleCommand(const char *cmdName) {
#if ARDUINOJSON_VERSION_MAJOR >= 7
  JsonDocument doc;
#else
  StaticJsonDocument<128> doc;
#endif
  doc["cmd"] = cmdName;
  serializeJson(doc, Serial);
  Serial.print('\n');
}

void handleResetAction() {
  awaitingResponse = false;
  currentStatus = "READY";
  lastQberDisplay = "--";
  lastSifted = 0;
  lastErrors = 0;
  digitalWrite(BUZZER_PIN, LOW);
  setIndicators(true, false, false);
  sendSimpleCommand("RESET");
  renderOled();
}

void handleIncomingLine(const char *line) {
#if ARDUINOJSON_VERSION_MAJOR >= 7
  JsonDocument doc;
#else
  StaticJsonDocument<512> doc;
#endif
  DeserializationError err = deserializeJson(doc, line);
  if (err) {
    // Ignore malformed incoming JSON without fabricating any QBER values
    return;
  }

  const char *msgType = doc["type"] | "";
  if (strcmp(msgType, "RESULT") == 0) {
    awaitingResponse = false;
    const char *statusStr = doc["status"] | "UNKNOWN";
    currentStatus = String(statusStr);
    lastSifted = doc["n_sifted"] | 0;
    lastErrors = doc["errors"] | 0;

    if (doc["qber_percent"].isNull()) {
      lastQberDisplay = "N/A";
    } else {
      float qber = doc["qber_percent"].as<float>();
      lastQberDisplay = String(qber, 2) + "%";
    }

    if (currentStatus == "ACCEPT") {
      setIndicators(true, false, false);
    } else if (currentStatus == "REVIEW") {
      setIndicators(false, false, true);
    } else if (currentStatus == "ABORT" || currentStatus == "ALERT") {
      setIndicators(false, true, false);
      triggerAlertBuzzer();
    } else {
      // INSUFFICIENT_SAMPLE or unrecognized status
      setIndicators(false, false, true);
    }
    renderOled();
  } else if (strcmp(msgType, "ACK") == 0) {
    const char *ackCmd = doc["cmd"] | "";
    if (strcmp(ackCmd, "RESET") == 0) {
      currentStatus = "READY";
      setIndicators(true, false, false);
      renderOled();
    }
  } else if (strcmp(msgType, "ERROR") == 0) {
    awaitingResponse = false;
    currentStatus = "PROTO ERR";
    lastQberDisplay = "--";
    setIndicators(false, false, true);
    renderOled();
  }
}

void pollSerialInput() {
  while (Serial.available() > 0) {
    char ch = static_cast<char>(Serial.read());
    if (ch == '\r') {
      continue;
    }
    if (ch == '\n') {
      if (rxIndex > 0) {
        rxBuffer[rxIndex] = '\0';
        handleIncomingLine(rxBuffer);
        rxIndex = 0;
      }
    } else if (rxIndex < (SERIAL_RX_BUFFER_SIZE - 1)) {
      rxBuffer[rxIndex++] = ch;
    } else {
      // Buffer overflow protection: discard oversized line cleanly
      rxIndex = 0;
    }
  }
}

void setup() {
  Serial.begin(SERIAL_BAUD);

  pinMode(BTN_RUN_PIN, INPUT_PULLUP);
  pinMode(BTN_EVE_PIN, INPUT_PULLUP);
  pinMode(BTN_RESET_PIN, INPUT_PULLUP);

  pinMode(LED_GREEN_PIN, OUTPUT);
  pinMode(LED_RED_PIN, OUTPUT);
  pinMode(LED_YELLOW_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);

  digitalWrite(BUZZER_PIN, LOW);
  setIndicators(true, false, false);

  Wire.begin(OLED_SDA_PIN, OLED_SCL_PIN);
  if (!display.begin(SSD1306_SWITCHCAPVCC, OLED_I2C_ADDR)) {
    // Signal OLED initialization issue via LEDs while keeping Serial active
    setIndicators(false, true, true);
  } else {
    renderOled();
  }

  sendSimpleCommand("PING");
}

void loop() {
  pollSerialInput();

  if (awaitingResponse && (millis() - runSentTimestamp >= RESPONSE_TIMEOUT_MS)) {
    awaitingResponse = false;
    currentStatus = "COM TIMEOUT";
    lastQberDisplay = "--";
    lastSifted = 0;
    lastErrors = 0;
    setIndicators(false, false, true);
    digitalWrite(BUZZER_PIN, LOW);
    renderOled();
  }

  if (readButtonPressed(btnEve)) {
    eveEnabled = !eveEnabled;
    if (!awaitingResponse) {
      renderOled();
    }
  }

  if (readButtonPressed(btnRun) && !awaitingResponse) {
    sendRunCommand();
  }

  if (readButtonPressed(btnReset)) {
    handleResetAction();
  }
}
