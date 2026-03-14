const linearDataset = [
  { x: -3.2, y: -4.01 },
  { x: -2.4, y: -2.71 },
  { x: -1.6, y: -1.79 },
  { x: -0.8, y: -0.69 },
  { x: 0.0, y: 0.44 },
  { x: 0.8, y: 1.51 },
  { x: 1.6, y: 2.74 },
  { x: 2.4, y: 3.85 },
  { x: 3.2, y: 4.82 },
];

const nnDataset = Array.from({ length: 25 }, (_, index) => {
  const x = -2.8 + (index * 5.6) / 24;
  const y = 0.65 * Math.sin(1.4 * x) + 0.18 * x;
  return { x, y };
});

const els = {
  modeLinear: document.getElementById("mode-linear"),
  modeNN: document.getElementById("mode-nn"),
  stepButton: document.getElementById("step-button"),
  trainButton: document.getElementById("train-button"),
  playButton: document.getElementById("play-button"),
  resetButton: document.getElementById("reset-button"),
  learningRate: document.getElementById("learning-rate"),
  trainSteps: document.getElementById("train-steps"),
  sampleSlider: document.getElementById("sample-slider"),
  sampleValue: document.getElementById("sample-value"),
  stepCount: document.getElementById("step-count"),
  lossValue: document.getElementById("loss-value"),
  gradientValue: document.getElementById("gradient-value"),
  modelSummary: document.getElementById("model-summary"),
  stepRibbon: document.getElementById("step-ribbon"),
  networkSvg: document.getElementById("network-svg"),
  matrixBreakdown: document.getElementById("matrix-breakdown"),
  landscapeCanvas: document.getElementById("landscape-canvas"),
  fitCanvas: document.getElementById("fit-canvas"),
  landscapeCaption: document.getElementById("landscape-caption"),
  fitCaption: document.getElementById("fit-caption"),
  currentMath: document.getElementById("current-math"),
  derivativeMath: document.getElementById("derivative-math"),
  conceptCopy: document.getElementById("concept-copy"),
};

function createDefaultLinearModel() {
  return {
    lr: 0.08,
    stepCount: 0,
    path: [],
    params: {
      w: -1.7,
      b: 2.4,
    },
  };
}

function createDefaultNNModel() {
  return {
    lr: 0.04,
    stepCount: 0,
    path: [],
    params: {
      w1: [-1.3, 0.55, 1.45],
      b1: [-0.25, 0.82, -0.88],
      w2: [1.15, -1.25, 0.92],
      b2: 0.32,
    },
  };
}

const state = {
  mode: "linear",
  sampleIndex: 3,
  trainSteps: 25,
  playTimer: null,
  latestResult: null,
  models: {
    linear: createDefaultLinearModel(),
    nn: createDefaultNNModel(),
  },
};

function getDataset(mode = state.mode) {
  return mode === "linear" ? linearDataset : nnDataset;
}

function getModel(mode = state.mode) {
  return state.models[mode];
}

function formatNumber(value, digits = 3) {
  if (!Number.isFinite(value)) {
    return "n/a";
  }
  const rounded = Number(value).toFixed(digits);
  return rounded === "-0.000" ? "0.000" : rounded;
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function mean(values) {
  return values.reduce((total, value) => total + value, 0) / values.length;
}

function sum(values) {
  return values.reduce((total, value) => total + value, 0);
}

function matrixMarkup(values, orientation = "row", digits = 3) {
  const className = orientation === "column" ? "matrix-column" : "matrix-row";
  const cells = values
    .map((value) => `<span>${formatNumber(value, digits)}</span>`)
    .join("");
  return `<span class="matrix ${className}">${cells}</span>`;
}

function mathBlock(innerMarkup) {
  return `<math display="block">${innerMarkup}</math>`;
}

function mathNumber(value, digits = 3) {
  const formatted = formatNumber(value, digits);
  if (formatted.startsWith("-")) {
    return `<mrow><mo>-</mo><mn>${formatted.slice(1)}</mn></mrow>`;
  }
  return `<mn>${formatted}</mn>`;
}

function mathVector(values, digits = 2) {
  return `
    <mfenced open="[" close="]">
      <mrow>${values
        .map((value, index) => `${index > 0 ? "<mo>,</mo>" : ""}${mathNumber(value, digits)}`)
        .join("")}</mrow>
    </mfenced>
  `;
}

function mathHatY() {
  return `<mover accent="true"><mi>y</mi><mo stretchy="false">^</mo></mover>`;
}

function mathRowVector(values, digits = 2) {
  return `
    <mfenced open="[" close="]">
      <mtable>
        <mtr>
          ${values.map((value) => `<mtd>${mathNumber(value, digits)}</mtd>`).join("")}
        </mtr>
      </mtable>
    </mfenced>
  `;
}

function mathColumnVector(values, digits = 2) {
  return `
    <mfenced open="[" close="]">
      <mtable>
        ${values.map((value) => `<mtr><mtd>${mathNumber(value, digits)}</mtd></mtr>`).join("")}
      </mtable>
    </mfenced>
  `;
}

function cloneNNParams(params) {
  return {
    w1: [...params.w1],
    b1: [...params.b1],
    w2: [...params.w2],
    b2: params.b2,
  };
}

function predictLinearAt(x, params) {
  return params.w * x + params.b;
}

function predictNNAt(x, params) {
  const hidden = params.w1.map((weight, index) =>
    Math.tanh(weight * x + params.b1[index]),
  );
  return (
    hidden.reduce((total, activation, index) => total + activation * params.w2[index], 0) +
    params.b2
  );
}

function evaluateLinearModel(model, sampleIndex = state.sampleIndex) {
  const params = model.params;
  const preds = linearDataset.map((point) => predictLinearAt(point.x, params));
  const residuals = preds.map((prediction, index) => prediction - linearDataset[index].y);
  const loss = mean(residuals.map((residual) => residual * residual));
  const gradients = {
    w: (2 / linearDataset.length) * sum(residuals.map((residual, index) => residual * linearDataset[index].x)),
    b: (2 / linearDataset.length) * sum(residuals),
  };
  const sample = linearDataset[sampleIndex];
  const samplePrediction = preds[sampleIndex];
  const sampleResidual = residuals[sampleIndex];

  return {
    mode: "linear",
    preds,
    residuals,
    loss,
    gradients,
    sample: {
      x: sample.x,
      y: sample.y,
      pred: samplePrediction,
      residual: sampleResidual,
      sampleLoss: sampleResidual * sampleResidual,
      dSampleLossDyHat: 2 * sampleResidual,
      dSampleLossDw: 2 * sampleResidual * sample.x,
      dSampleLossDb: 2 * sampleResidual,
    },
  };
}

function evaluateNNModel(model, sampleIndex = state.sampleIndex) {
  const params = model.params;
  const z1 = [];
  const a1 = [];
  const preds = [];
  const residuals = [];

  for (const point of nnDataset) {
    const sampleZ = params.w1.map((weight, index) => weight * point.x + params.b1[index]);
    const sampleA = sampleZ.map((value) => Math.tanh(value));
    const prediction =
      sampleA.reduce((total, activation, index) => total + activation * params.w2[index], 0) +
      params.b2;

    z1.push(sampleZ);
    a1.push(sampleA);
    preds.push(prediction);
    residuals.push(prediction - point.y);
  }

  const loss = mean(residuals.map((residual) => residual * residual));
  const dLossDyHat = residuals.map((residual) => (2 / nnDataset.length) * residual);
  const gradients = {
    w1: [0, 0, 0],
    b1: [0, 0, 0],
    w2: [0, 0, 0],
    b2: sum(dLossDyHat),
  };

  for (let row = 0; row < nnDataset.length; row += 1) {
    for (let hiddenIndex = 0; hiddenIndex < 3; hiddenIndex += 1) {
      gradients.w2[hiddenIndex] += dLossDyHat[row] * a1[row][hiddenIndex];

      const hiddenDelta =
        dLossDyHat[row] * params.w2[hiddenIndex] * (1 - a1[row][hiddenIndex] * a1[row][hiddenIndex]);

      gradients.w1[hiddenIndex] += hiddenDelta * nnDataset[row].x;
      gradients.b1[hiddenIndex] += hiddenDelta;
    }
  }

  const point = nnDataset[sampleIndex];
  const sampleResidual = residuals[sampleIndex];
  const sampleDyHat = 2 * sampleResidual;
  const dSampleLossDw1 = params.w1.map((_, index) => {
    return sampleDyHat * params.w2[index] * (1 - a1[sampleIndex][index] * a1[sampleIndex][index]) * point.x;
  });
  const dSampleLossDb1 = params.b1.map((_, index) => {
    return sampleDyHat * params.w2[index] * (1 - a1[sampleIndex][index] * a1[sampleIndex][index]);
  });

  return {
    mode: "nn",
    preds,
    residuals,
    loss,
    gradients,
    sample: {
      x: point.x,
      y: point.y,
      pred: preds[sampleIndex],
      residual: sampleResidual,
      sampleLoss: sampleResidual * sampleResidual,
      z1: z1[sampleIndex],
      a1: a1[sampleIndex],
      dSampleLossDyHat: sampleDyHat,
      dSampleLossDw1,
      dSampleLossDb1,
      dSampleLossDw2: [...a1[sampleIndex]].map((activation) => sampleDyHat * activation),
      dSampleLossDb2: sampleDyHat,
    },
  };
}

function evaluateCurrentMode(mode = state.mode, sampleIndex = state.sampleIndex) {
  const model = getModel(mode);
  return mode === "linear"
    ? evaluateLinearModel(model, sampleIndex)
    : evaluateNNModel(model, sampleIndex);
}

function gradientNorm(mode, result) {
  if (mode === "linear") {
    return Math.hypot(result.gradients.w, result.gradients.b);
  }
  const values = [
    ...result.gradients.w1,
    ...result.gradients.b1,
    ...result.gradients.w2,
    result.gradients.b2,
  ];
  return Math.sqrt(sum(values.map((value) => value * value)));
}

function currentPointForLandscape(mode = state.mode) {
  const params = getModel(mode).params;
  if (mode === "linear") {
    return { x: params.w, y: params.b };
  }
  return { x: params.w1[0], y: params.w2[0] };
}

function pushPathPoint(mode = state.mode) {
  const model = getModel(mode);
  model.path.push(currentPointForLandscape(mode));
  if (model.path.length > 180) {
    model.path.shift();
  }
}

function resetMode(mode = state.mode) {
  stopPlayback();
  state.models[mode] = mode === "linear" ? createDefaultLinearModel() : createDefaultNNModel();
  pushPathPoint(mode);
  render();
}

function applyGradientStep(mode = state.mode) {
  const model = getModel(mode);
  const result = evaluateCurrentMode(mode);

  if (mode === "linear") {
    model.params.w -= model.lr * result.gradients.w;
    model.params.b -= model.lr * result.gradients.b;
  } else {
    model.params.w1 = model.params.w1.map(
      (value, index) => value - model.lr * result.gradients.w1[index],
    );
    model.params.b1 = model.params.b1.map(
      (value, index) => value - model.lr * result.gradients.b1[index],
    );
    model.params.w2 = model.params.w2.map(
      (value, index) => value - model.lr * result.gradients.w2[index],
    );
    model.params.b2 -= model.lr * result.gradients.b2;
  }

  model.stepCount += 1;
  pushPathPoint(mode);
}

function trainMany(steps) {
  for (let index = 0; index < steps; index += 1) {
    applyGradientStep();
  }
  render();
}

function setMode(mode) {
  if (state.mode === mode) {
    return;
  }
  stopPlayback();
  state.mode = mode;
  const dataset = getDataset(mode);
  state.sampleIndex = clamp(state.sampleIndex, 0, dataset.length - 1);
  if (getModel(mode).path.length === 0) {
    pushPathPoint(mode);
  }
  render();
}

function stopPlayback() {
  if (state.playTimer) {
    window.clearInterval(state.playTimer);
    state.playTimer = null;
  }
  els.playButton.textContent = "Play";
}

function togglePlayback() {
  if (state.playTimer) {
    stopPlayback();
    return;
  }
  state.playTimer = window.setInterval(() => {
    applyGradientStep();
    render();
  }, 260);
  els.playButton.textContent = "Pause";
}

function updateControls(result) {
  const model = getModel();
  const dataset = getDataset();

  els.modeLinear.classList.toggle("active", state.mode === "linear");
  els.modeNN.classList.toggle("active", state.mode === "nn");

  els.learningRate.value = String(model.lr);
  els.trainSteps.value = String(state.trainSteps);
  els.trainButton.textContent = `Train ${state.trainSteps} ${state.trainSteps === 1 ? "step" : "steps"}`;

  els.sampleSlider.max = String(dataset.length - 1);
  els.sampleSlider.value = String(state.sampleIndex);
  els.sampleValue.textContent = `sample ${state.sampleIndex}  (x = ${formatNumber(result.sample.x, 2)})`;
}

function updateStats(result) {
  const model = getModel();
  const norm = gradientNorm(state.mode, result);
  els.stepCount.textContent = String(model.stepCount);
  els.lossValue.textContent = formatNumber(result.loss, 4);
  els.gradientValue.textContent = formatNumber(norm, 4);

  if (state.mode === "linear") {
    els.modelSummary.textContent = `w = ${formatNumber(model.params.w, 3)}, b = ${formatNumber(
      model.params.b,
      3,
    )}`;
  } else {
    els.modelSummary.textContent =
      `W1[0] = ${formatNumber(model.params.w1[0], 3)}, ` +
      `W2[0] = ${formatNumber(model.params.w2[0], 3)}, ` +
      `b2 = ${formatNumber(model.params.b2, 3)}`;
  }
}

function renderStepRibbon() {
  const labels =
    state.mode === "linear"
      ? [
          "1. read x",
          "2. multiply by w and add b",
          "3. compare prediction to y",
          "4. compute dL/dw and dL/db",
          "5. move downhill",
        ]
      : [
          "1. feed x into the hidden layer",
          "2. matrix multiply and add bias",
          "3. apply tanh",
          "4. compute loss",
          "5. backpropagate and update",
        ];
  els.stepRibbon.innerHTML = labels
    .map((label, index) => `<span class="step-chip ${index < 5 ? "active" : ""}">${label}</span>`)
    .join("");
}

function edgeColor(weight) {
  return weight >= 0 ? "#2a9d8f" : "#e76f51";
}

function edgeWidth(weight) {
  return 2 + Math.min(7, Math.abs(weight) * 2.4);
}

function svgCircleNode(cx, cy, radius, title, value, fill) {
  return `
    <g>
      <circle cx="${cx}" cy="${cy}" r="${radius}" fill="${fill}" stroke="rgba(16,33,43,0.16)" stroke-width="2"></circle>
      <text x="${cx}" y="${cy - 8}" text-anchor="middle" class="svg-label" font-size="14" font-weight="700">${title}</text>
      <text x="${cx}" y="${cy + 12}" text-anchor="middle" class="svg-label" font-size="13">${value}</text>
    </g>
  `;
}

function svgWeightLabel(x, y, label, options = {}) {
  const {
    fontSize = 11.5,
    height = 24,
    minWidth = 72,
    fill = "rgba(255,249,237,0.92)",
  } = options;
  const width = Math.max(minWidth, 18 + label.length * (fontSize * 0.58));
  return `
    <g>
      <rect x="${x - width / 2}" y="${y - height / 2}" width="${width}" height="${height}" rx="${height / 2}" fill="${fill}"></rect>
      <text x="${x}" y="${y + fontSize / 3}" text-anchor="middle" class="svg-label" font-size="${fontSize}">${label}</text>
    </g>
  `;
}

function svgInfoCard(x, y, width, lines) {
  const height = 18 + lines.length * 17;
  const text = lines
    .map(
      (line, index) =>
        `<text x="${x + width / 2}" y="${y + 23 + index * 17}" text-anchor="middle" class="svg-muted" font-size="12.5">${line}</text>`,
    )
    .join("");

  return `
    <g>
      <rect x="${x}" y="${y}" width="${width}" height="${height}" rx="16" fill="rgba(255,249,237,0.88)" stroke="rgba(16,33,43,0.08)"></rect>
      ${text}
    </g>
  `;
}

function renderLinearNetwork(result) {
  const model = getModel("linear");
  const { sample } = result;
  const lossValue = sample.residual * sample.residual;
  const svg = `
    <defs>
      <filter id="soft-shadow" x="-20%" y="-20%" width="140%" height="140%">
        <feDropShadow dx="0" dy="10" stdDeviation="10" flood-color="#10212b" flood-opacity="0.18"></feDropShadow>
      </filter>
      <marker id="arrow-head" markerWidth="10" markerHeight="10" refX="7" refY="5" orient="auto">
        <path d="M0,0 L10,5 L0,10 z" fill="#10212b"></path>
      </marker>
    </defs>
    <rect x="24" y="36" width="512" height="268" rx="28" fill="rgba(16,33,43,0.04)"></rect>
    <line x1="126" y1="112" x2="284" y2="170" stroke="${edgeColor(model.params.w)}" stroke-width="${edgeWidth(
      model.params.w,
    )}" filter="url(#soft-shadow)"></line>
    <line x1="126" y1="228" x2="284" y2="170" stroke="${edgeColor(model.params.b)}" stroke-width="${edgeWidth(
      model.params.b,
    )}" filter="url(#soft-shadow)"></line>
    <line x1="350" y1="170" x2="452" y2="170" stroke="#10212b" stroke-width="3.5" marker-end="url(#arrow-head)"></line>
    ${svgCircleNode(92, 112, 34, "x", formatNumber(sample.x, 2), "rgba(42,157,143,0.18)")}
    ${svgCircleNode(92, 228, 34, "bias", "1.00", "rgba(233,196,106,0.22)")}
    ${svgCircleNode(312, 170, 40, "ŷ", formatNumber(sample.pred, 3), "rgba(16,33,43,0.08)")}
    ${svgCircleNode(488, 170, 36, "loss", formatNumber(lossValue, 3), "rgba(231,111,81,0.16)")}
    ${svgWeightLabel(180, 128, `w = ${formatNumber(model.params.w, 2)}`)}
    ${svgWeightLabel(180, 212, `b = ${formatNumber(model.params.b, 2)}`)}
    ${svgInfoCard(352, 214, 132, [
      `target y = ${formatNumber(sample.y, 2)}`,
      `error = ${formatNumber(sample.residual, 2)}`,
    ])}
  `;
  els.networkSvg.innerHTML = svg;
}

function renderNNNetwork(result) {
  const model = getModel("nn");
  const { sample } = result;
  const hiddenY = [78, 170, 262];
  const parts = [];

  parts.push(`
    <defs>
      <filter id="soft-shadow" x="-20%" y="-20%" width="140%" height="140%">
        <feDropShadow dx="0" dy="10" stdDeviation="10" flood-color="#10212b" flood-opacity="0.18"></feDropShadow>
      </filter>
      <marker id="arrow-head" markerWidth="10" markerHeight="10" refX="7" refY="5" orient="auto">
        <path d="M0,0 L10,5 L0,10 z" fill="#10212b"></path>
      </marker>
    </defs>
    <rect x="24" y="24" width="512" height="292" rx="28" fill="rgba(16,33,43,0.04)"></rect>
  `);

  for (let index = 0; index < 3; index += 1) {
    parts.push(`
      <line x1="114" y1="112" x2="268" y2="${hiddenY[index]}" stroke="${edgeColor(
        model.params.w1[index],
      )}" stroke-width="${edgeWidth(model.params.w1[index])}" filter="url(#soft-shadow)"></line>
      <line x1="114" y1="228" x2="268" y2="${hiddenY[index]}" stroke="${edgeColor(
        model.params.b1[index],
      )}" stroke-width="${edgeWidth(model.params.b1[index])}" filter="url(#soft-shadow)"></line>
      <line x1="324" y1="${hiddenY[index]}" x2="420" y2="164" stroke="${edgeColor(
        model.params.w2[index],
      )}" stroke-width="${edgeWidth(model.params.w2[index])}" filter="url(#soft-shadow)"></line>
      ${svgWeightLabel(170, hiddenY[index] - 18, `w1[${index}] = ${formatNumber(
        model.params.w1[index],
        2,
      )}`, { minWidth: 82 })}
      ${svgWeightLabel(170, hiddenY[index] + 18, `b1[${index}] = ${formatNumber(
        model.params.b1[index],
        2,
      )}`, { minWidth: 82 })}
      ${svgWeightLabel(366, 100 + index * 62, `w2[${index}] = ${formatNumber(
        model.params.w2[index],
        2,
      )}`, { minWidth: 84 })}
      ${svgCircleNode(
        296,
        hiddenY[index],
        30,
        `h${index + 1}`,
        `a = ${formatNumber(sample.a1[index], 2)}`,
        "rgba(233,196,106,0.22)",
      )}
      ${svgWeightLabel(296, hiddenY[index] + 47, `z = ${formatNumber(sample.z1[index], 2)}`, {
        minWidth: 72,
        fill: "rgba(255,249,237,0.76)",
      })}
    `);
  }

  parts.push(`
    ${svgCircleNode(92, 112, 34, "x", formatNumber(sample.x, 2), "rgba(42,157,143,0.18)")}
    ${svgCircleNode(92, 228, 34, "bias", "1.00", "rgba(233,196,106,0.22)")}
    ${svgCircleNode(454, 164, 38, "ŷ", formatNumber(sample.pred, 3), "rgba(16,33,43,0.08)")}
    <line x1="486" y1="140" x2="506" y2="102" stroke="#10212b" stroke-width="3.2" marker-end="url(#arrow-head)"></line>
    <rect x="454" y="28" width="82" height="56" rx="18" fill="rgba(231,111,81,0.16)" stroke="rgba(16,33,43,0.12)"></rect>
    <text x="495" y="52" text-anchor="middle" class="svg-label" font-size="14" font-weight="700">loss</text>
    <text x="495" y="70" text-anchor="middle" class="svg-label" font-size="13">${formatNumber(
      sample.sampleLoss,
      3,
    )}</text>
    ${svgInfoCard(392, 220, 132, [
      `target y = ${formatNumber(sample.y, 2)}`,
      `error = ${formatNumber(sample.residual, 2)}`,
    ])}
  `);

  els.networkSvg.innerHTML = parts.join("");
}

function renderNetwork(result) {
  if (state.mode === "linear") {
    renderLinearNetwork(result);
  } else {
    renderNNNetwork(result);
  }
}

function renderLinearMatrix(result) {
  const model = getModel("linear");
  const { sample } = result;
  els.matrixBreakdown.innerHTML = `
    <div class="equation-card">
      <p class="equation-title">Forward pass for the selected example</p>
      <div class="equation-math">
        ${mathBlock(`
          <mrow>
            ${mathHatY()}
            <mo>=</mo>
            ${mathRowVector([sample.x, 1], 2)}
            <mo>&#x22C5;</mo>
            ${mathColumnVector([model.params.w, model.params.b], 3)}
            <mo>=</mo>
            ${mathNumber(sample.pred, 3)}
          </mrow>
        `)}
      </div>
      <p class="shape-note">
        This is matrix multiplication in its smallest useful form: one row of inputs times one
        column of learnable numbers.
      </p>
    </div>
    <div class="equation-card">
      <p class="equation-title">Loss on that example</p>
      <div class="equation-math">
        ${mathBlock(`
          <mrow>
            <msub><mi>L</mi><mtext>sample</mtext></msub>
            <mo>=</mo>
            <msup>
              <mrow>
                <mo>(</mo>
                ${mathHatY()}
                <mo>-</mo>
                <mi>y</mi>
                <mo>)</mo>
              </mrow>
              <mn>2</mn>
            </msup>
            <mo>=</mo>
            <msup>
              <mrow>
                <mo>(</mo>
                ${mathNumber(sample.pred, 3)}
                <mo>-</mo>
                ${mathNumber(sample.y, 3)}
                <mo>)</mo>
              </mrow>
              <mn>2</mn>
            </msup>
            <mo>=</mo>
            ${mathNumber(sample.sampleLoss, 3)}
          </mrow>
        `)}
      </div>
      <p class="shape-note">
        Training uses the average of this quantity over all ${linearDataset.length} points.
      </p>
    </div>
  `;
}

function renderNNMatrix(result) {
  const model = getModel("nn");
  const { sample } = result;
  els.matrixBreakdown.innerHTML = `
    <div class="equation-card">
      <p class="equation-title">Hidden layer matrix multiply</p>
      <div class="equation-math">
        ${mathBlock(`
          <mrow>
            <msup><mi>z</mi><mrow><mo>(</mo><mn>1</mn><mo>)</mo></mrow></msup>
            <mo>=</mo>
            ${mathColumnVector(model.params.w1, 2)}
            <mi>x</mi>
            <mo>+</mo>
            ${mathColumnVector(model.params.b1, 2)}
            <mo>=</mo>
            ${mathColumnVector(sample.z1, 2)}
          </mrow>
        `)}
      </div>
      <p class="shape-note">
        One matrix multiply computes three weighted sums at once, which is why hidden layers scale
        so well.
      </p>
    </div>
    <div class="equation-card">
      <p class="equation-title">Activation and output layer</p>
      <div class="equation-math">
        ${mathBlock(`
          <mrow>
            <msup><mi>a</mi><mrow><mo>(</mo><mn>1</mn><mo>)</mo></mrow></msup>
            <mo>=</mo>
            <mi mathvariant="normal">tanh</mi>
            <mo>(</mo>
            <msup><mi>z</mi><mrow><mo>(</mo><mn>1</mn><mo>)</mo></mrow></msup>
            <mo>)</mo>
            <mo>=</mo>
            ${mathColumnVector(sample.a1, 2)}
          </mrow>
        `)}
        ${mathBlock(`
          <mrow>
            ${mathHatY()}
            <mo>=</mo>
            ${mathRowVector(model.params.w2, 2)}
            <mo>&#x22C5;</mo>
            ${mathColumnVector(sample.a1, 2)}
            <mo>+</mo>
            ${mathNumber(model.params.b2, 2)}
            <mo>=</mo>
            ${mathNumber(sample.pred, 3)}
          </mrow>
        `)}
      </div>
      <p class="shape-note">
        The hidden units let the model bend a straight input into a curved output.
      </p>
    </div>
  `;
}

function renderMatrixBreakdown(result) {
  if (state.mode === "linear") {
    renderLinearMatrix(result);
  } else {
    renderNNMatrix(result);
  }
}

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(10, rect.width);
  const height = Math.max(10, rect.height);
  const context = canvas.getContext("2d");
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx: context, width, height };
}

function createScale(domainMin, domainMax, rangeMin, rangeMax) {
  const span = domainMax - domainMin;
  return (value) => {
    if (span === 0) {
      return rangeMin;
    }
    return rangeMin + ((value - domainMin) / span) * (rangeMax - rangeMin);
  };
}

function invertScale(value, rangeMin, rangeMax, domainMin, domainMax) {
  if (rangeMax === rangeMin) {
    return domainMin;
  }
  return domainMin + ((value - rangeMin) / (rangeMax - rangeMin)) * (domainMax - domainMin);
}

function mixColor(a, b, t) {
  return [
    Math.round(a[0] + (b[0] - a[0]) * t),
    Math.round(a[1] + (b[1] - a[1]) * t),
    Math.round(a[2] + (b[2] - a[2]) * t),
  ];
}

function paletteColor(t) {
  const safeT = clamp(t, 0, 1);
  const low = [42, 157, 143];
  const mid = [233, 196, 106];
  const high = [231, 111, 81];
  const rgb = safeT < 0.55 ? mixColor(low, mid, safeT / 0.55) : mixColor(mid, high, (safeT - 0.55) / 0.45);
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

function getLandscapeConfig(mode = state.mode) {
  const currentModel = getModel(mode);

  if (mode === "linear") {
    return {
      xLabel: "w",
      yLabel: "b",
      note: "Exact mean-squared-error landscape for the line parameters.",
      xRange: [-3.6, 3.6],
      yRange: [-2.4, 3.8],
      lossAt: (xValue, yValue) => {
        const tempModel = {
          lr: currentModel.lr,
          stepCount: currentModel.stepCount,
          path: currentModel.path,
          params: { w: xValue, b: yValue },
        };
        return evaluateLinearModel(tempModel, state.sampleIndex).loss;
      },
      gradient: (result) => ({ x: result.gradients.w, y: result.gradients.b }),
      setParams: (xValue, yValue) => {
        currentModel.params.w = xValue;
        currentModel.params.b = yValue;
      },
    };
  }

  return {
    xLabel: "W1[0]",
    yLabel: "W2[0]",
    note: "A 2D slice through a 10-parameter neural network loss surface.",
    xRange: [-3.2, 3.2],
    yRange: [-3.0, 3.0],
    lossAt: (xValue, yValue) => {
      const tempModel = {
        lr: currentModel.lr,
        stepCount: currentModel.stepCount,
        path: currentModel.path,
        params: cloneNNParams(currentModel.params),
      };
      tempModel.params.w1[0] = xValue;
      tempModel.params.w2[0] = yValue;
      return evaluateNNModel(tempModel, state.sampleIndex).loss;
    },
    gradient: (result) => ({ x: result.gradients.w1[0], y: result.gradients.w2[0] }),
    setParams: (xValue, yValue) => {
      currentModel.params.w1[0] = xValue;
      currentModel.params.w2[0] = yValue;
    },
  };
}

function drawArrow(ctx, fromX, fromY, toX, toY) {
  const dx = toX - fromX;
  const dy = toY - fromY;
  const length = Math.hypot(dx, dy);
  if (!length) {
    return;
  }
  const maxLength = 80;
  const minLength = 16;
  let scale = 1;
  if (length > maxLength) {
    scale = maxLength / length;
  } else if (length < minLength) {
    scale = minLength / length;
  }

  const endX = fromX + dx * scale;
  const endY = fromY + dy * scale;
  const angle = Math.atan2(endY - fromY, endX - fromX);

  ctx.save();
  ctx.strokeStyle = "#10212b";
  ctx.fillStyle = "#10212b";
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  ctx.moveTo(fromX, fromY);
  ctx.lineTo(endX, endY);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(endX, endY);
  ctx.lineTo(endX - 12 * Math.cos(angle - Math.PI / 6), endY - 12 * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(endX - 12 * Math.cos(angle + Math.PI / 6), endY - 12 * Math.sin(angle + Math.PI / 6));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function renderLandscape(result) {
  const { ctx, width, height } = setupCanvas(els.landscapeCanvas);
  const config = getLandscapeConfig();
  const margin = { top: 22, right: 20, bottom: 42, left: 52 };
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const cols = 66;
  const rows = 54;
  const xScale = createScale(config.xRange[0], config.xRange[1], margin.left, width - margin.right);
  const yScale = createScale(config.yRange[0], config.yRange[1], height - margin.bottom, margin.top);
  const losses = [];
  let minLoss = Infinity;
  let maxLoss = -Infinity;

  for (let row = 0; row < rows; row += 1) {
    const yValue = config.yRange[1] - (row / (rows - 1)) * (config.yRange[1] - config.yRange[0]);
    for (let col = 0; col < cols; col += 1) {
      const xValue = config.xRange[0] + (col / (cols - 1)) * (config.xRange[1] - config.xRange[0]);
      const loss = config.lossAt(xValue, yValue);
      losses.push(loss);
      minLoss = Math.min(minLoss, loss);
      maxLoss = Math.max(maxLoss, loss);
    }
  }

  ctx.clearRect(0, 0, width, height);
  const safeSpread = maxLoss - minLoss || 1;
  const bandCount = 7;
  const normalized = losses.map((loss) => Math.log1p(loss - minLoss) / Math.log1p(safeSpread + 1));

  const cellWidth = plotWidth / cols;
  const cellHeight = plotHeight / rows;

  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < cols; col += 1) {
      const index = row * cols + col;
      const shade = normalized[index];
      ctx.fillStyle = paletteColor(shade);
      ctx.fillRect(
        margin.left + col * cellWidth,
        margin.top + row * cellHeight,
        cellWidth + 1,
        cellHeight + 1,
      );
    }
  }

  ctx.save();
  ctx.strokeStyle = "rgba(255,255,255,0.24)";
  ctx.lineWidth = 0.8;
  for (let row = 0; row < rows - 1; row += 1) {
    for (let col = 0; col < cols - 1; col += 1) {
      const index = row * cols + col;
      const currentBand = Math.floor(normalized[index] * bandCount);
      const rightBand = Math.floor(normalized[index + 1] * bandCount);
      const lowerBand = Math.floor(normalized[index + cols] * bandCount);
      const startX = margin.left + col * cellWidth;
      const startY = margin.top + row * cellHeight;

      if (currentBand !== rightBand) {
        ctx.beginPath();
        ctx.moveTo(startX + cellWidth, startY);
        ctx.lineTo(startX + cellWidth, startY + cellHeight);
        ctx.stroke();
      }
      if (currentBand !== lowerBand) {
        ctx.beginPath();
        ctx.moveTo(startX, startY + cellHeight);
        ctx.lineTo(startX + cellWidth, startY + cellHeight);
        ctx.stroke();
      }
    }
  }
  ctx.restore();

  ctx.save();
  ctx.fillStyle = "rgba(255,255,255,0.16)";
  ctx.fillRect(margin.left, margin.top, plotWidth, plotHeight);
  ctx.restore();

  ctx.save();
  ctx.strokeStyle = "rgba(16,33,43,0.18)";
  ctx.lineWidth = 1;
  ctx.strokeRect(margin.left, margin.top, plotWidth, plotHeight);

  for (let tick = 0; tick <= 6; tick += 1) {
    const x = margin.left + (tick / 6) * plotWidth;
    const y = margin.top + (tick / 6) * plotHeight;

    ctx.strokeStyle = "rgba(16,33,43,0.08)";
    ctx.beginPath();
    ctx.moveTo(x, margin.top);
    ctx.lineTo(x, height - margin.bottom);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(margin.left, y);
    ctx.lineTo(width - margin.right, y);
    ctx.stroke();

    ctx.fillStyle = "#35515f";
    ctx.font = '12px "Trebuchet MS", "Gill Sans", sans-serif';
    const xValue = config.xRange[0] + (tick / 6) * (config.xRange[1] - config.xRange[0]);
    const yValue = config.yRange[1] - (tick / 6) * (config.yRange[1] - config.yRange[0]);
    ctx.fillText(formatNumber(xValue, 1), x - 10, height - margin.bottom + 20);
    ctx.fillText(formatNumber(yValue, 1), 10, y + 4);
  }

  ctx.fillStyle = "#10212b";
  ctx.font = '13px "Trebuchet MS", "Gill Sans", sans-serif';
  ctx.fillText(config.xLabel, width / 2 - 10, height - 10);
  ctx.save();
  ctx.translate(16, height / 2 + 12);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText(config.yLabel, 0, 0);
  ctx.restore();
  ctx.restore();

  const path = getModel().path;
  if (path.length > 1) {
    ctx.save();
    ctx.strokeStyle = "rgba(255,255,255,0.86)";
    ctx.lineWidth = 2.8;
    ctx.beginPath();
    path.forEach((point, index) => {
      const x = xScale(point.x);
      const y = yScale(point.y);
      if (index === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
    });
    ctx.stroke();
    ctx.restore();
  }

  const currentPoint = currentPointForLandscape();
  const gradient = config.gradient(result);
  const updatePoint = {
    x: currentPoint.x - getModel().lr * gradient.x,
    y: currentPoint.y - getModel().lr * gradient.y,
  };
  const currentX = xScale(currentPoint.x);
  const currentY = yScale(currentPoint.y);
  const updateX = xScale(updatePoint.x);
  const updateY = yScale(updatePoint.y);

  drawArrow(ctx, currentX, currentY, updateX, updateY);

  ctx.save();
  ctx.fillStyle = "#10212b";
  ctx.strokeStyle = "#f5eedb";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(currentX, currentY, 7, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
  ctx.restore();

  els.landscapeCaption.textContent = config.note;
}

function getModelCurvePoints(mode, params, steps = 120) {
  const dataset = getDataset(mode);
  const minX = dataset[0].x;
  const maxX = dataset[dataset.length - 1].x;
  const points = [];

  for (let index = 0; index < steps; index += 1) {
    const x = minX + (index / (steps - 1)) * (maxX - minX);
    const y = mode === "linear" ? predictLinearAt(x, params) : predictNNAt(x, params);
    points.push({ x, y });
  }

  return points;
}

function renderFit(result) {
  const { ctx, width, height } = setupCanvas(els.fitCanvas);
  const dataset = getDataset();
  const model = getModel();
  const curve = getModelCurvePoints(state.mode, model.params);
  const margin = { top: 18, right: 20, bottom: 40, left: 56 };
  const xValues = [...dataset.map((point) => point.x), ...curve.map((point) => point.x)];
  const yValues = [...dataset.map((point) => point.y), ...curve.map((point) => point.y)];
  const xMin = Math.min(...xValues);
  const xMax = Math.max(...xValues);
  const yMin = Math.min(...yValues);
  const yMax = Math.max(...yValues);
  const xPad = (xMax - xMin) * 0.08 || 1;
  const yPad = (yMax - yMin) * 0.12 || 1;
  const xScale = createScale(xMin - xPad, xMax + xPad, margin.left, width - margin.right);
  const yScale = createScale(yMin - yPad, yMax + yPad, height - margin.bottom, margin.top);

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "rgba(255,255,255,0.72)";
  ctx.fillRect(margin.left, margin.top, width - margin.left - margin.right, height - margin.top - margin.bottom);

  ctx.save();
  for (let tick = 0; tick <= 6; tick += 1) {
    const x = margin.left + (tick / 6) * (width - margin.left - margin.right);
    const y = margin.top + (tick / 6) * (height - margin.top - margin.bottom);
    ctx.strokeStyle = "rgba(16,33,43,0.08)";
    ctx.beginPath();
    ctx.moveTo(x, margin.top);
    ctx.lineTo(x, height - margin.bottom);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(margin.left, y);
    ctx.lineTo(width - margin.right, y);
    ctx.stroke();
  }

  ctx.strokeStyle = "rgba(16,33,43,0.18)";
  ctx.lineWidth = 1.1;
  ctx.strokeRect(margin.left, margin.top, width - margin.left - margin.right, height - margin.top - margin.bottom);
  ctx.restore();

  ctx.save();
  ctx.strokeStyle = "#10212b";
  ctx.lineWidth = 3.2;
  ctx.beginPath();
  curve.forEach((point, index) => {
    const px = xScale(point.x);
    const py = yScale(point.y);
    if (index === 0) {
      ctx.moveTo(px, py);
    } else {
      ctx.lineTo(px, py);
    }
  });
  ctx.stroke();
  ctx.restore();

  const sample = dataset[state.sampleIndex];
  const samplePrediction = result.preds[state.sampleIndex];

  ctx.save();
  ctx.strokeStyle = "rgba(231,111,81,0.78)";
  ctx.setLineDash([8, 8]);
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  ctx.moveTo(xScale(sample.x), yScale(sample.y));
  ctx.lineTo(xScale(sample.x), yScale(samplePrediction));
  ctx.stroke();
  ctx.restore();

  ctx.save();
  dataset.forEach((point, index) => {
    const selected = index === state.sampleIndex;
    ctx.beginPath();
    ctx.arc(xScale(point.x), yScale(point.y), selected ? 7 : 5, 0, Math.PI * 2);
    ctx.fillStyle = selected ? "#e76f51" : "#2a9d8f";
    ctx.fill();
    if (selected) {
      ctx.strokeStyle = "#10212b";
      ctx.lineWidth = 2.5;
      ctx.stroke();
    }
  });
  ctx.restore();

  ctx.save();
  ctx.beginPath();
  ctx.arc(xScale(sample.x), yScale(samplePrediction), 6, 0, Math.PI * 2);
  ctx.fillStyle = "#10212b";
  ctx.fill();
  ctx.restore();

  ctx.fillStyle = "#10212b";
  ctx.font = '13px "Trebuchet MS", "Gill Sans", sans-serif';
  ctx.fillText("x", width / 2, height - 10);
  ctx.save();
  ctx.translate(18, height / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("y", 0, 0);
  ctx.restore();

  els.fitCaption.textContent =
    state.mode === "linear"
      ? "Points are the data, the dark line is the current model, and the coral segment is the selected residual."
      : "The same training loop now bends a nonlinear curve by using hidden neurons instead of just one line.";
}

function renderCurrentMath(result) {
  const model = getModel();

  if (state.mode === "linear") {
    const { sample } = result;
    els.currentMath.innerHTML = `
      <p>
        For the highlighted point, the model does one weighted sum: multiply the input by the weight,
        then shift the result with the bias.
      </p>
      <div class="formula-stack">
        <div class="formula-line">
          ${mathBlock(`
            <mrow>
              ${mathHatY()}
              <mo>=</mo>
              <mi>w</mi>
              <mo>&#x00D7;</mo>
              <mi>x</mi>
              <mo>+</mo>
              <mi>b</mi>
              <mo>=</mo>
              ${mathNumber(model.params.w, 3)}
              <mo>&#x00D7;</mo>
              ${mathNumber(sample.x, 3)}
              <mo>+</mo>
              ${mathNumber(model.params.b, 3)}
              <mo>=</mo>
              ${mathNumber(sample.pred, 3)}
            </mrow>
          `)}
          <p class="math-caption">Prediction is the output of the current parameters on this one example.</p>
        </div>
        <div class="formula-line">
          ${mathBlock(`
            <mrow>
              <msub><mi>L</mi><mtext>sample</mtext></msub>
              <mo>=</mo>
              <msup>
                <mrow>
                  <mo>(</mo>
                  ${mathHatY()}
                  <mo>-</mo>
                  <mi>y</mi>
                  <mo>)</mo>
                </mrow>
                <mn>2</mn>
              </msup>
              <mo>=</mo>
              <msup>
                <mrow>
                  <mo>(</mo>
                  ${mathNumber(sample.pred, 3)}
                  <mo>-</mo>
                  ${mathNumber(sample.y, 3)}
                  <mo>)</mo>
                </mrow>
                <mn>2</mn>
              </msup>
              <mo>=</mo>
              ${mathNumber(sample.sampleLoss, 3)}
            </mrow>
          `)}
          <p class="math-caption">Squaring makes large mistakes matter more and keeps all losses non-negative.</p>
        </div>
        <div class="formula-line">
          ${mathBlock(`
            <mrow>
              <mi>L</mi>
              <mo>=</mo>
              <mtext>mean</mtext>
              <mo>(</mo>
              <msup>
                <mrow>
                  <mo>(</mo>
                  ${mathHatY()}
                  <mo>-</mo>
                  <mi>y</mi>
                  <mo>)</mo>
                </mrow>
                <mn>2</mn>
              </msup>
              <mo>)</mo>
              <mo>=</mo>
              ${mathNumber(result.loss, 4)}
            </mrow>
          `)}
          <p class="math-caption">Training uses the average loss over all visible points, not just the selected one.</p>
        </div>
      </div>
      <div class="note-box">
        Matrix multiplication is not a different kind of math. It is a compact way to perform many weighted sums in one step.
      </div>
    `;
    return;
  }

  const { sample } = result;
  els.currentMath.innerHTML = `
    <p>
      The hidden layer makes several weighted sums at once, the activation bends them, and the output
      layer mixes those bent signals into one prediction.
    </p>
    <div class="formula-stack">
      <div class="formula-line">
        ${mathBlock(`
          <mrow>
            <msup><mi>z</mi><mrow><mo>(</mo><mn>1</mn><mo>)</mo></mrow></msup>
            <mo>=</mo>
            <msup><mi>W</mi><mrow><mo>(</mo><mn>1</mn><mo>)</mo></mrow></msup>
            <mi>x</mi>
            <mo>+</mo>
            <msup><mi>b</mi><mrow><mo>(</mo><mn>1</mn><mo>)</mo></mrow></msup>
            <mo>=</mo>
            ${mathVector(sample.z1, 2)}
          </mrow>
        `)}
        <p class="math-caption">Each entry in z^(1) is a weighted sum before the nonlinearity is applied.</p>
      </div>
      <div class="formula-line">
        ${mathBlock(`
          <mrow>
            <msup><mi>a</mi><mrow><mo>(</mo><mn>1</mn><mo>)</mo></mrow></msup>
            <mo>=</mo>
            <mi mathvariant="normal">tanh</mi>
            <mo>(</mo>
            <msup><mi>z</mi><mrow><mo>(</mo><mn>1</mn><mo>)</mo></mrow></msup>
            <mo>)</mo>
            <mo>=</mo>
            ${mathVector(sample.a1, 2)}
          </mrow>
        `)}
        <p class="math-caption">The activation is what lets the network bend a straight input into a curved response.</p>
      </div>
      <div class="formula-line">
        ${mathBlock(`
          <mrow>
            ${mathHatY()}
            <mo>=</mo>
            <msup><mi>W</mi><mrow><mo>(</mo><mn>2</mn><mo>)</mo></mrow></msup>
            <msup><mi>a</mi><mrow><mo>(</mo><mn>1</mn><mo>)</mo></mrow></msup>
            <mo>+</mo>
            <msup><mi>b</mi><mrow><mo>(</mo><mn>2</mn><mo>)</mo></mrow></msup>
            <mo>=</mo>
            ${mathNumber(sample.pred, 3)}
          </mrow>
        `)}
        <p class="math-caption">The output layer is still a weighted sum, but now it is summing hidden features instead of raw input.</p>
      </div>
      <div class="formula-line">
        ${mathBlock(`
          <mrow>
            <mi>L</mi>
            <mo>=</mo>
            <mtext>mean</mtext>
            <mo>(</mo>
            <msup>
              <mrow>
                <mo>(</mo>
                ${mathHatY()}
                <mo>-</mo>
                <mi>y</mi>
                <mo>)</mo>
              </mrow>
              <mn>2</mn>
            </msup>
            <mo>)</mo>
            <mo>=</mo>
            ${mathNumber(result.loss, 4)}
          </mrow>
        `)}
        <p class="math-caption">The loss is computed in exactly the same way as before. Only the prediction rule changed.</p>
      </div>
    </div>
    <div class="note-box">
      One hidden neuron is still just a weighted sum plus bias. A hidden layer is many of those computations happening in parallel.
    </div>
  `;
}

function renderDerivativeMath(result) {
  const model = getModel();

  if (state.mode === "linear") {
    const { sample } = result;
    const nextW = model.params.w - model.lr * result.gradients.w;
    const nextB = model.params.b - model.lr * result.gradients.b;
    els.derivativeMath.innerHTML = `
      <p>
        A derivative is the local slope. It answers this question: if a parameter changes by a tiny amount,
        how does the loss respond at this exact position?
      </p>
      <div class="formula-stack">
        <div class="formula-line">
          ${mathBlock(`
            <mrow>
              <mfrac>
                <mrow><mi>d</mi><msub><mi>L</mi><mtext>sample</mtext></msub></mrow>
                <mrow><mi>d</mi>${mathHatY()}</mrow>
              </mfrac>
              <mo>=</mo>
              <mn>2</mn>
              <mo>(</mo>
              ${mathHatY()}
              <mo>-</mo>
              <mi>y</mi>
              <mo>)</mo>
              <mo>=</mo>
              ${mathNumber(sample.dSampleLossDyHat, 3)}
            </mrow>
          `)}
          <p class="math-caption">This is the slope of loss with respect to the prediction itself.</p>
        </div>
        <div class="formula-line">
          ${mathBlock(`
            <mrow>
              <mfrac>
                <mrow><mi>d</mi><msub><mi>L</mi><mtext>sample</mtext></msub></mrow>
                <mrow><mi>d</mi><mi>w</mi></mrow>
              </mfrac>
              <mo>=</mo>
              <mn>2</mn>
              <mo>(</mo>
              ${mathHatY()}
              <mo>-</mo>
              <mi>y</mi>
              <mo>)</mo>
              <mi>x</mi>
              <mo>=</mo>
              ${mathNumber(sample.dSampleLossDw, 3)}
            </mrow>
          `)}
          <p class="math-caption">Because w influences the prediction through x, the input appears in the derivative.</p>
        </div>
        <div class="formula-line">
          ${mathBlock(`
            <mrow>
              <mfrac><mrow><mi>d</mi><mi>L</mi></mrow><mrow><mi>d</mi><mi>w</mi></mrow></mfrac>
              <mo>=</mo>
              ${mathNumber(result.gradients.w, 4)}
              <mspace width="1.2em"></mspace>
              <mfrac><mrow><mi>d</mi><mi>L</mi></mrow><mrow><mi>d</mi><mi>b</mi></mrow></mfrac>
              <mo>=</mo>
              ${mathNumber(result.gradients.b, 4)}
            </mrow>
          `)}
          <p class="math-caption">These are the average slopes across the whole dataset.</p>
        </div>
        <div class="formula-line">
          ${mathBlock(`
            <mrow>
              <msub><mi>w</mi><mtext>new</mtext></msub>
              <mo>=</mo>
              <mi>w</mi>
              <mo>-</mo>
              <mi mathvariant="normal">lr</mi>
              <mfrac><mrow><mi>d</mi><mi>L</mi></mrow><mrow><mi>d</mi><mi>w</mi></mrow></mfrac>
              <mo>=</mo>
              ${mathNumber(nextW, 3)}
            </mrow>
          `)}
          ${mathBlock(`
            <mrow>
              <msub><mi>b</mi><mtext>new</mtext></msub>
              <mo>=</mo>
              <mi>b</mi>
              <mo>-</mo>
              <mi mathvariant="normal">lr</mi>
              <mfrac><mrow><mi>d</mi><mi>L</mi></mrow><mrow><mi>d</mi><mi>b</mi></mrow></mfrac>
              <mo>=</mo>
              ${mathNumber(nextB, 3)}
            </mrow>
          `)}
          <p class="math-caption">Subtracting the gradient means moving against the uphill direction.</p>
        </div>
      </div>
      <div class="note-box">
        If a derivative is positive, moving that parameter upward would increase the loss. Gradient descent therefore steps in the opposite direction.
      </div>
    `;
    return;
  }

  const { sample } = result;
  const nextW10 = model.params.w1[0] - model.lr * result.gradients.w1[0];
  const nextW20 = model.params.w2[0] - model.lr * result.gradients.w2[0];
  els.derivativeMath.innerHTML = `
    <p>
      Backpropagation is the chain rule applied layer by layer. The loss affects the output, the output
      affects each hidden activation, and each hidden activation affects the weights that created it.
    </p>
    <div class="formula-stack">
      <div class="formula-line">
        ${mathBlock(`
          <mrow>
            <mfrac>
              <mrow><mi>d</mi><msub><mi>L</mi><mtext>sample</mtext></msub></mrow>
              <mrow><mi>d</mi>${mathHatY()}</mrow>
            </mfrac>
            <mo>=</mo>
            <mn>2</mn>
            <mo>(</mo>
            ${mathHatY()}
            <mo>-</mo>
            <mi>y</mi>
            <mo>)</mo>
            <mo>=</mo>
            ${mathNumber(sample.dSampleLossDyHat, 3)}
          </mrow>
        `)}
        <p class="math-caption">The loss first sends one error signal back from the prediction.</p>
      </div>
      <div class="formula-line">
        ${mathBlock(`
          <mrow>
            <mfrac>
              <mrow><mi>d</mi><msub><mi>L</mi><mtext>sample</mtext></msub></mrow>
              <mrow><mi>d</mi><msub><mi>W2</mi><mn>0</mn></msub></mrow>
            </mfrac>
            <mo>=</mo>
            <mfrac>
              <mrow><mi>d</mi><msub><mi>L</mi><mtext>sample</mtext></msub></mrow>
              <mrow><mi>d</mi>${mathHatY()}</mrow>
            </mfrac>
            <msub><mi>a1</mi><mn>0</mn></msub>
            <mo>=</mo>
            ${mathNumber(sample.dSampleLossDw2[0], 3)}
          </mrow>
        `)}
        <p class="math-caption">Output weights get credit or blame in proportion to the hidden activation they multiplied.</p>
      </div>
      <div class="formula-line">
        ${mathBlock(`
          <mrow>
            <mfrac>
              <mrow><mi>d</mi><msub><mi>L</mi><mtext>sample</mtext></msub></mrow>
              <mrow><mi>d</mi><msub><mi>W1</mi><mn>0</mn></msub></mrow>
            </mfrac>
            <mo>=</mo>
            <mfrac>
              <mrow><mi>d</mi><msub><mi>L</mi><mtext>sample</mtext></msub></mrow>
              <mrow><mi>d</mi>${mathHatY()}</mrow>
            </mfrac>
            <msub><mi>W2</mi><mn>0</mn></msub>
            <mo>(</mo>
            <mn>1</mn>
            <mo>-</mo>
            <msup><msub><mi>a1</mi><mn>0</mn></msub><mn>2</mn></msup>
            <mo>)</mo>
            <mi>x</mi>
            <mo>=</mo>
            ${mathNumber(sample.dSampleLossDw1[0], 3)}
          </mrow>
        `)}
        <p class="math-caption">That is the chain rule: output slope times hidden-to-output slope times hidden activation slope times input slope.</p>
      </div>
      <div class="formula-line">
        ${mathBlock(`
          <mrow>
            <msub><mi>W1</mi><mtext>0,new</mtext></msub>
            <mo>=</mo>
            ${mathNumber(nextW10, 3)}
            <mspace width="1.2em"></mspace>
            <msub><mi>W2</mi><mtext>0,new</mtext></msub>
            <mo>=</mo>
            ${mathNumber(nextW20, 3)}
          </mrow>
        `)}
        <p class="math-caption">The network repeats this for every parameter, not just these two highlighted ones.</p>
      </div>
    </div>
    <div class="note-box">
      The gradient is one slope per parameter. Backpropagation is the efficient bookkeeping system that computes all of those slopes together.
    </div>
  `;
}

function renderConceptCopy(result) {
  const gradient = gradientNorm(state.mode, result);
  const conceptItems =
    state.mode === "linear"
      ? [
          "The point on the loss map and the line in the fit plot are the same parameters shown in two different spaces.",
          "A positive derivative means increasing that parameter would raise the loss, so gradient descent moves the other way.",
          "The learning rate controls step size: too small is slow, too large can overshoot the valley.",
        ]
      : [
          "Each hidden neuron still starts as a weighted sum plus bias; the nonlinearity is what makes the network more expressive than a line.",
          "Backpropagation passes the output error backward so each earlier weight learns how much it contributed to the final mistake.",
          "The landscape shown here is only a two-dimensional slice through a much larger optimization problem.",
        ];

  els.conceptCopy.innerHTML = `
    <span class="formula-chip">current gradient size: ${formatNumber(gradient, 4)}</span>
    <p>
      Differentiation gives direction. A derivative says which way the loss changes when a parameter changes.
      Collecting all of those slopes creates the gradient, and the negative gradient points downhill.
    </p>
    <div class="teaching-list">
      ${conceptItems.map((item) => `<div class="teaching-item">${item}</div>`).join("")}
    </div>
  `;
}

function renderExplanations(result) {
  renderCurrentMath(result);
  renderDerivativeMath(result);
  renderConceptCopy(result);
}

function render() {
  const result = evaluateCurrentMode();
  state.latestResult = result;
  updateControls(result);
  updateStats(result);
  renderStepRibbon();
  renderNetwork(result);
  renderMatrixBreakdown(result);
  renderLandscape(result);
  renderFit(result);
  renderExplanations(result);
}

function handleLandscapeClick(event) {
  const canvas = els.landscapeCanvas;
  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  const config = getLandscapeConfig();
  const margin = { top: 22, right: 20, bottom: 42, left: 52 };
  const width = rect.width;
  const height = rect.height;

  if (
    x < margin.left ||
    x > width - margin.right ||
    y < margin.top ||
    y > height - margin.bottom
  ) {
    return;
  }

  const paramX = invertScale(x, margin.left, width - margin.right, config.xRange[0], config.xRange[1]);
  const paramY = invertScale(y, height - margin.bottom, margin.top, config.yRange[0], config.yRange[1]);
  config.setParams(paramX, paramY);
  pushPathPoint();
  render();
}

function attachEvents() {
  els.modeLinear.addEventListener("click", () => setMode("linear"));
  els.modeNN.addEventListener("click", () => setMode("nn"));

  els.stepButton.addEventListener("click", () => {
    applyGradientStep();
    render();
  });

  els.trainButton.addEventListener("click", () => trainMany(state.trainSteps));
  els.playButton.addEventListener("click", () => togglePlayback());
  els.resetButton.addEventListener("click", () => resetMode());

  els.learningRate.addEventListener("change", (event) => {
    const value = Number.parseFloat(event.target.value);
    if (Number.isFinite(value) && value >= 0) {
      getModel().lr = value;
      render();
      return;
    }
    els.learningRate.value = String(getModel().lr);
  });

  els.trainSteps.addEventListener("change", (event) => {
    const value = Number.parseInt(event.target.value, 10);
    if (Number.isFinite(value) && value >= 1) {
      state.trainSteps = value;
      render();
      return;
    }
    els.trainSteps.value = String(state.trainSteps);
  });

  els.sampleSlider.addEventListener("input", (event) => {
    state.sampleIndex = Number(event.target.value);
    render();
  });

  els.landscapeCanvas.addEventListener("click", handleLandscapeClick);
  window.addEventListener("resize", () => render());
}

function initialize() {
  pushPathPoint("linear");
  pushPathPoint("nn");
  attachEvents();
  render();
}

initialize();
