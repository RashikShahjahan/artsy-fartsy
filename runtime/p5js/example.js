function setup() {
  createCanvas(1920, 1200);
  background("#111c30");
  noFill();
  translate(width / 2, height / 2);
  strokeWeight(2);
  for (let i = 0; i < 48; i++) {
    stroke(210 + i % 3 * 15, 168, 100, 160);
    push();
    rotate(TWO_PI * i / 48);
    ellipse(0, -220, 180, 480);
    pop();
  }
  noLoop();
}
