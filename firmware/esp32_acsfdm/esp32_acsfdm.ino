/*
 * ACSFDM - Automated Corn Seed and Fertilizer Dispensing Machine
 * ESP32 Firmware (Serial + Wi-Fi TCP Vision Bridge + Standalone Button Fallback)
 *
 * Matches Thesis Diagram-IPO (p. 36) & Flowchart (p. 38):
 *  Inputs:
 *    - ON/OFF button
 *    - HYBRID (1 seed/hole) & OPV (3 seeds/hole) mode buttons
 *    - Seed outlet proximity sensor (interrupt pulse counting)
 *    - Optional physical end-of-line sensor
 *  Outputs:
 *    - Forward drive motor driver (PWM + IN1/IN2)
 *    - Dibbling actuator servo/PWM
 *    - Seed dispensing servo/PWM
 *    - Fertilizer dispensing servo/PWM (~4g per activation)
 *    - Farmer notification buzzer & status LED
 */

#include <WiFi.h>

// ===================== PIN DEFINITIONS (Adjust to your wiring) =====================
static const int PIN_BTN_POWER  = 13;  // ON/OFF push button (active LOW with INPUT_PULLUP)
static const int PIN_BTN_HYBRID = 12;  // HYBRID mode button (1 seed per hole)
static const int PIN_BTN_OPV    = 14;  // OPV mode button (3 seeds per hole)
static const int PIN_PROX_SEED  = 27;  // Proximity sensor at seed dispensing outlet
static const int PIN_PROX_EOL   = 26;  // Optional physical end-of-line sensor (active LOW)

static const int PIN_MOTOR_PWM  = 25;  // Drive motor ENA PWM
static const int PIN_MOTOR_IN1  = 33;  // Drive motor IN1
static const int PIN_MOTOR_IN2  = 32;  // Drive motor IN2

static const int PIN_SERVO_DIBBLE = 18; // Dibbler mechanism PWM (50Hz servo)
static const int PIN_SERVO_SEED   = 19; // Seed dispenser PWM (50Hz servo)
static const int PIN_SERVO_FERT   = 21; // Fertilizer dispenser PWM (50Hz servo)

static const int PIN_BUZZER     = 22;  // Notification buzzer
static const int PIN_LED_STATUS = 2;   // Built-in status LED

// ===================== WIFI ACCESS POINT SETTINGS =====================
static const char* AP_SSID = "ACSFDM_ROBOT";
static const char* AP_PASS = "acsfdm1234";
static const uint16_t TCP_PORT = 8888;

WiFiServer tcpServer(TCP_PORT);
WiFiClient tcpClient;

// ===================== PWM SERVO HELPER (50 Hz) =====================
// Compatible with ESP32 Arduino Core 2.x (ledcSetup/ledcAttachPin) and 3.x (ledcAttach)
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
void setupPwmPin(int pin, int /*ch*/, int freqHz, int resBits) {
  ledcAttach(pin, freqHz, resBits);
}
void writePwmDuty(int pin, int /*ch*/, uint32_t duty) {
  ledcWrite(pin, duty);
}
#else
void setupPwmPin(int pin, int ch, int freqHz, int resBits) {
  ledcSetup(ch, freqHz, resBits);
  ledcAttachPin(pin, ch);
}
void writePwmDuty(int /*pin*/, int ch, uint32_t duty) {
  ledcWrite(ch, duty);
}
#endif

static const int CH_MOTOR  = 0;
static const int CH_DIBBLE = 1;
static const int CH_SEED   = 2;
static const int CH_FERT   = 3;

void setServoAngle(int pin, int ch, int angleDeg) {
  angleDeg = constrain(angleDeg, 0, 180);
  // 16-bit timer at 50 Hz (20 ms period): 0.5 ms..2.5 ms => ~1638..8192
  uint32_t us = map(angleDeg, 0, 180, 500, 2500);
  uint32_t duty = (us * 65535UL) / 20000UL;
  writePwmDuty(pin, ch, duty);
}

// ===================== STATE & TELEMETRY =====================
volatile uint32_t g_seedPulseCount = 0;
volatile uint32_t g_lastPulseMs = 0;

bool g_poweredOn = true;
String g_seedMode = "HYBRID";
int g_targetSeeds = 1;
String g_serialBuf = "";
String g_tcpBuf = "";

void IRAM_ATTR onSeedProxISR() {
  uint32_t now = millis();
  if (now - g_lastPulseMs > 35) {  // 35 ms hardware debounce
    g_seedPulseCount++;
    g_lastPulseMs = now;
  }
}

void sendTelemetry(const String& msg) {
  Serial.println(msg);
  if (tcpClient && tcpClient.connected()) {
    tcpClient.println(msg);
  }
}

void beepNotify(int beeps, int onMs = 140, int offMs = 100) {
  for (int i = 0; i < beeps; i++) {
    digitalWrite(PIN_BUZZER, HIGH);
    digitalWrite(PIN_LED_STATUS, HIGH);
    delay(onMs);
    digitalWrite(PIN_BUZZER, LOW);
    digitalWrite(PIN_LED_STATUS, LOW);
    if (i + 1 < beeps) delay(offMs);
  }
}

void driveStop() {
  digitalWrite(PIN_MOTOR_IN1, LOW);
  digitalWrite(PIN_MOTOR_IN2, LOW);
  writePwmDuty(PIN_MOTOR_PWM, CH_MOTOR, 0);
}

void driveForward(uint8_t pwmSpeed = 165) {
  if (!g_poweredOn) {
    driveStop();
    return;
  }
  digitalWrite(PIN_MOTOR_IN1, HIGH);
  digitalWrite(PIN_MOTOR_IN2, LOW);
  writePwmDuty(PIN_MOTOR_PWM, CH_MOTOR, pwmSpeed);
}

void executeDibble() {
  driveStop();
  setServoAngle(PIN_SERVO_DIBBLE, CH_DIBBLE, 110);  // Plunge dibbler
  delay(450);
  setServoAngle(PIN_SERVO_DIBBLE, CH_DIBBLE, 10);   // Retract dibbler
  delay(250);
  sendTelemetry("TEL:ACTION_DONE:DIBBLE");
}

void executeSeedDispense(int count) {
  driveStop();
  noInterrupts();
  g_seedPulseCount = 0;
  interrupts();

  for (int i = 0; i < count; i++) {
    setServoAngle(PIN_SERVO_SEED, CH_SEED, 95);     // Open seed gate / index disc
    delay(260);
    setServoAngle(PIN_SERVO_SEED, CH_SEED, 10);     // Return gate
    delay(200);
  }

  noInterrupts();
  uint32_t detected = g_seedPulseCount;
  interrupts();

  sendTelemetry("TEL:PROX_SEED:" + String(detected));
  if (detected == 0) {
    sendTelemetry("TEL:LOW_SEED");
    beepNotify(3, 180, 90);
  }
  sendTelemetry("TEL:ACTION_DONE:SEED");
}

void executeFertilizerDispense(float /*grams*/) {
  driveStop();
  setServoAngle(PIN_SERVO_FERT, CH_FERT, 105);      // Release ~4g pellet dose
  delay(480);
  setServoAngle(PIN_SERVO_FERT, CH_FERT, 10);       // Close fertilizer gate
  delay(220);
  sendTelemetry("TEL:ACTION_DONE:FERT");
}

void handleCommand(String cmd) {
  cmd.trim();
  if (cmd.length() == 0) return;

  if (cmd == "CMD:PING") {
    sendTelemetry("TEL:PONG");
  } else if (cmd == "CMD:STOP") {
    driveStop();
  } else if (cmd == "CMD:MOVE_FWD") {
    driveForward(165);
  } else if (cmd.startsWith("CMD:MODE:")) {
    String mode = cmd.substring(9);
    mode.trim();
    if (mode == "OPV") {
      g_seedMode = "OPV";
      g_targetSeeds = 3;
    } else {
      g_seedMode = "HYBRID";
      g_targetSeeds = 1;
    }
    beepNotify(1, 70, 0);
  } else if (cmd == "CMD:DIBBLE") {
    executeDibble();
  } else if (cmd.startsWith("CMD:SEED:")) {
    int count = cmd.substring(9).toInt();
    if (count < 1) count = g_targetSeeds;
    executeSeedDispense(count);
  } else if (cmd.startsWith("CMD:FERT:")) {
    float grams = cmd.substring(9).toFloat();
    executeFertilizerDispense(grams > 0 ? grams : 4.0f);
  } else if (cmd == "CMD:LINE_END") {
    driveStop();
    beepNotify(4, 220, 120);
  } else if (cmd.startsWith("CMD:ALERT:")) {
    driveStop();
    beepNotify(3, 250, 100);
  }
}

void pollButtons() {
  static uint32_t lastBtnMs = 0;
  uint32_t now = millis();
  if (now - lastBtnMs < 280) return;

  if (digitalRead(PIN_BTN_POWER) == LOW) {
    lastBtnMs = now;
    g_poweredOn = !g_poweredOn;
    if (!g_poweredOn) driveStop();
    sendTelemetry(String("TEL:BTN_POWER:") + (g_poweredOn ? "ON" : "OFF"));
    beepNotify(1, 90, 0);
  } else if (digitalRead(PIN_BTN_HYBRID) == LOW) {
    lastBtnMs = now;
    g_seedMode = "HYBRID";
    g_targetSeeds = 1;
    sendTelemetry("TEL:BTN_MODE:HYBRID");
    beepNotify(1, 60, 0);
  } else if (digitalRead(PIN_BTN_OPV) == LOW) {
    lastBtnMs = now;
    g_seedMode = "OPV";
    g_targetSeeds = 3;
    sendTelemetry("TEL:BTN_MODE:OPV");
    beepNotify(2, 60, 60);
  }
}

void setup() {
  Serial.begin(115200);

  pinMode(PIN_BTN_POWER, INPUT_PULLUP);
  pinMode(PIN_BTN_HYBRID, INPUT_PULLUP);
  pinMode(PIN_BTN_OPV, INPUT_PULLUP);
  pinMode(PIN_PROX_SEED, INPUT_PULLUP);
  pinMode(PIN_PROX_EOL, INPUT_PULLUP);

  pinMode(PIN_MOTOR_IN1, OUTPUT);
  pinMode(PIN_MOTOR_IN2, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_LED_STATUS, OUTPUT);

  setupPwmPin(PIN_MOTOR_PWM, CH_MOTOR, 1000, 8);
  setupPwmPin(PIN_SERVO_DIBBLE, CH_DIBBLE, 50, 16);
  setupPwmPin(PIN_SERVO_SEED, CH_SEED, 50, 16);
  setupPwmPin(PIN_SERVO_FERT, CH_FERT, 50, 16);

  driveStop();
  setServoAngle(PIN_SERVO_DIBBLE, CH_DIBBLE, 10);
  setServoAngle(PIN_SERVO_SEED, CH_SEED, 10);
  setServoAngle(PIN_SERVO_FERT, CH_FERT, 10);

  attachInterrupt(digitalPinToInterrupt(PIN_PROX_SEED), onSeedProxISR, FALLING);

  WiFi.softAP(AP_SSID, AP_PASS);
  tcpServer.begin();
  digitalWrite(PIN_LED_STATUS, HIGH);
  Serial.print("ACSFDM ESP32 ready. AP IP: ");
  Serial.println(WiFi.softAPIP());
}

void loop() {
  pollButtons();

  // Accept incoming Wi-Fi TCP client from Python vision controller
  if (tcpServer.hasClient()) {
    if (!tcpClient || !tcpClient.connected()) {
      tcpClient = tcpServer.accept();
    } else {
      tcpServer.accept().stop();
    }
  }

  // Read Serial commands
  while (Serial.available()) {
    char ch = (char)Serial.read();
    if (ch == '\n') {
      handleCommand(g_serialBuf);
      g_serialBuf = "";
    } else if (ch != '\r') {
      g_serialBuf += ch;
    }
  }

  // Read Wi-Fi TCP commands
  if (tcpClient && tcpClient.connected()) {
    while (tcpClient.available()) {
      char ch = (char)tcpClient.read();
      if (ch == '\n') {
        handleCommand(g_tcpBuf);
        g_tcpBuf = "";
      } else if (ch != '\r') {
        g_tcpBuf += ch;
      }
    }
  }

  delay(5);
}
