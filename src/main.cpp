#include <Arduino.h>
#include <Wire.h>
#include "MAX30105.h"

MAX30105 particleSensor;
const int GSR_PIN = A2;

void setup() {
  Serial.begin(115200);
  delay(1000);
  Wire.begin();

  Serial.println("Starting...");

  if (!particleSensor.begin(Wire, I2C_SPEED_STANDARD)) {
    Serial.println("MAX30102 not found");
    while (1);
  }

  particleSensor.setup(60, 4, 2, 100, 411, 4096);
  particleSensor.setPulseAmplitudeRed(0x0A);
  particleSensor.setPulseAmplitudeIR(0x24);

  Serial.println("time_ms,gsr,ir");
}

void loop() {
  int gsr = analogRead(GSR_PIN);
  long ir = particleSensor.getIR();

  Serial.print(millis());
  Serial.print(",");
  Serial.print(gsr);
  Serial.print(",");
  Serial.println(ir);

  delay(50);
}