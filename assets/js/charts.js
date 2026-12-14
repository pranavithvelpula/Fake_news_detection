/* Draws the dashboard and model-performance charts with Chart.js (bundled locally in chart.umd.js). */
(function () {
  "use strict";
  if (typeof Chart === "undefined") { return; }

  var css = getComputedStyle(document.documentElement);
  function v(name) { return css.getPropertyValue(name).trim(); }
  var C = {
    real: v("--real-bar"), fake: v("--fake-bar"), verify: v("--verify-bar"), brand: v("--brand"),
    ink: v("--ink"), slate: v("--slate"), rule: v("--rule"), mute: v("--mute")
  };
  var palette = [C.brand, "#c98a12", "#6b4fa3"];

  Chart.defaults.font.family = v("--font-body");
  Chart.defaults.color = C.slate;
  Chart.defaults.borderColor = C.rule;
  Chart.defaults.maintainAspectRatio = false;
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
  Chart.defaults.plugins.legend.labels.boxWidth = 8;

  function readJSON(id) {
    var el = document.getElementById(id);
    if (!el) { return null; }
    try { return JSON.parse(el.textContent); } catch (e) { return null; }
  }
  function canvas(id) { return document.getElementById(id); }

  // ---------------- Dashboard ----------------
  var dash = readJSON("dashboard-data");
  if (dash) {
    var activity = canvas("activityChart");
    if (activity) {
      new Chart(activity, {
        type: "bar",
        data: {
          labels: dash.labels,
          datasets: [
            { label: "Likely real", data: dash.series.REAL, backgroundColor: C.real, borderRadius: 3 },
            { label: "Likely fake", data: dash.series.FAKE, backgroundColor: C.fake, borderRadius: 3 },
            { label: "Needs verification", data: dash.series.NEEDS_VERIFICATION, backgroundColor: C.verify, borderRadius: 3 }
          ]
        },
        options: {
          scales: {
            x: { stacked: true, grid: { display: false } },
            y: { stacked: true, beginAtZero: true, ticks: { precision: 0 } }
          },
          plugins: { legend: { position: "bottom" } }
        }
      });
    }
    var dist = canvas("distributionChart");
    if (dist) {
      new Chart(dist, {
        type: "doughnut",
        data: {
          labels: ["Likely real", "Likely fake", "Needs verification"],
          datasets: [{ data: dash.distribution, backgroundColor: [C.real, C.fake, C.verify], borderWidth: 2, borderColor: "#fff" }]
        },
        options: { cutout: "62%", plugins: { legend: { position: "bottom" } } }
      });
    }
  }

  // ---------------- Model performance ----------------
  var perf = readJSON("performance-data");
  if (perf) {
    var cmp = canvas("compareChart");
    if (cmp) {
      var labels = ["Accuracy", "Precision", "Recall", "F1-score"];
      var keys = ["accuracy", "precision", "recall", "f1"];
      new Chart(cmp, {
        type: "bar",
        data: {
          labels: labels,
          datasets: perf.names.map(function (name, i) {
            return {
              label: name,
              data: keys.map(function (k) { return perf.metrics[k][i]; }),
              backgroundColor: palette[i % palette.length], borderRadius: 3
            };
          })
        },
        options: {
          scales: {
            y: { min: Math.max(0, Math.floor(Math.min.apply(null, [].concat.apply([], keys.map(function (k) { return perf.metrics[k]; }))) - 3)), max: 100, title: { display: true, text: "% on held-out test set" } },
            x: { grid: { display: false } }
          },
          plugins: { legend: { position: "bottom" }, tooltip: { callbacks: { label: function (c) { return c.dataset.label + ": " + c.parsed.y.toFixed(2) + "%"; } } } }
        }
      });
    }
    var roc = canvas("rocChart");
    if (roc) {
      var sets = perf.roc.map(function (m, i) {
        return {
          label: m.name,
          data: m.fpr.map(function (x, j) { return { x: x, y: m.tpr[j] }; }),
          borderColor: palette[i % palette.length], backgroundColor: palette[i % palette.length],
          borderWidth: 2, pointRadius: 0, tension: 0, showLine: true
        };
      });
      sets.push({ label: "Random guessing", data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: C.mute, borderDash: [5, 5], borderWidth: 1, pointRadius: 0, showLine: true });
      new Chart(roc, {
        type: "scatter",
        data: { datasets: sets },
        options: {
          scales: {
            x: { min: 0, max: 1, title: { display: true, text: "False positive rate" } },
            y: { min: 0, max: 1, title: { display: true, text: "True positive rate" } }
          },
          plugins: { legend: { position: "bottom" } }
        }
      });
    }
    var shift = canvas("shiftChart");
    if (shift && perf.shift && Object.keys(perf.shift).length) {
      var keysShift = Object.keys(perf.shift);
      var nice = { logistic_regression: "Logistic Regression", random_forest: "Random Forest", lstm: "LSTM" };
      new Chart(shift, {
        type: "bar",
        data: {
          labels: keysShift.map(function (k) { return nice[k] || k; }),
          datasets: [
            { label: "Random test split", data: keysShift.map(function (k) { return perf.in_dist[k]; }), backgroundColor: C.brand, borderRadius: 3 },
            { label: "Unseen news sections", data: keysShift.map(function (k) { return perf.shift[k]; }), backgroundColor: C.verify, borderRadius: 3 }
          ]
        },
        options: {
          scales: { y: { min: 70, max: 100, title: { display: true, text: "Accuracy %" } }, x: { grid: { display: false } } },
          plugins: { legend: { position: "bottom" } }
        }
      });
    }
    var hist = canvas("historyChart");
    if (hist && perf.lstm_history && perf.lstm_history.length) {
      new Chart(hist, {
        type: "line",
        data: {
          labels: perf.lstm_history.map(function (h) { return "Epoch " + h.epoch; }),
          datasets: [
            { label: "Training accuracy", data: perf.lstm_history.map(function (h) { return h.accuracy * 100; }), borderColor: C.brand, backgroundColor: C.brand, tension: .25 },
            { label: "Validation accuracy", data: perf.lstm_history.map(function (h) { return h.val_accuracy * 100; }), borderColor: C.verify, backgroundColor: C.verify, tension: .25 }
          ]
        },
        options: { scales: { y: { title: { display: true, text: "Accuracy %" } } }, plugins: { legend: { position: "bottom" } } }
      });
    }
  }
})();
