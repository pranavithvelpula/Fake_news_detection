/* Newsproof - small UI helpers. No inline scripts are used anywhere (strict Content-Security-Policy). */
(function () {
  "use strict";

  // --- mobile navigation ---
  var body = document.body;
  var menuBtn = document.querySelector("[data-nav-toggle]");
  var scrim = document.querySelector(".scrim");
  if (menuBtn) {
    menuBtn.addEventListener("click", function () {
      var open = body.classList.toggle("nav-open");
      menuBtn.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }
  if (scrim) {
    scrim.addEventListener("click", function () { body.classList.remove("nav-open"); });
  }

  // --- show / hide password ---
  document.querySelectorAll("[data-toggle-password]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var input = document.getElementById(btn.getAttribute("data-toggle-password"));
      if (!input) { return; }
      var show = input.type === "password";
      input.type = show ? "text" : "password";
      btn.setAttribute("aria-label", show ? "Hide password" : "Show password");
      btn.setAttribute("aria-pressed", show ? "true" : "false");
    });
  });

  // --- live password rules checklist ---
  var rules = {
    length: function (v) { return v.length >= 8; },
    lower: function (v) { return /[a-z]/.test(v); },
    upper: function (v) { return /[A-Z]/.test(v); },
    number: function (v) { return /\d/.test(v); },
    special: function (v) { return /[^A-Za-z0-9]/.test(v); }
  };
  document.querySelectorAll("[data-password-rules]").forEach(function (list) {
    var input = document.getElementById(list.getAttribute("data-password-rules"));
    if (!input) { return; }
    var update = function () {
      list.querySelectorAll("li").forEach(function (li) {
        var test = rules[li.getAttribute("data-rule")];
        li.classList.toggle("ok", !!test && test(input.value));
      });
    };
    input.addEventListener("input", update);
    update();
  });

  // --- confirm before destructive actions ---
  document.querySelectorAll("form[data-confirm]").forEach(function (form) {
    form.addEventListener("submit", function (e) {
      if (!window.confirm(form.getAttribute("data-confirm"))) { e.preventDefault(); }
    });
  });

  // --- character counters ---
  document.querySelectorAll("[data-counter-for]").forEach(function (el) {
    var input = document.getElementById(el.getAttribute("data-counter-for"));
    var max = parseInt(el.getAttribute("data-max"), 10);
    if (!input) { return; }
    var update = function () {
      var n = input.value.length;
      el.textContent = n.toLocaleString() + " / " + max.toLocaleString() + " characters";
      el.classList.toggle("over", n > max);
    };
    input.addEventListener("input", update);
    update();
  });

  // --- busy state while a form is being processed ---
  function resetBusy() {
    document.querySelectorAll("form[data-busy] button[type=submit]").forEach(function (b) {
      b.disabled = false;
      b.classList.remove("is-loading");
      if (b.dataset.label) { b.textContent = b.dataset.label; }
    });
  }
  document.querySelectorAll("form[data-busy]").forEach(function (form) {
    form.addEventListener("submit", function () {
      var btn = form.querySelector("button[type=submit]");
      if (!btn) { return; }
      btn.dataset.label = btn.textContent;
      btn.classList.add("is-loading");
      // Disable after the browser has collected the form data.
      window.setTimeout(function () {
        btn.disabled = true;
        btn.textContent = form.getAttribute("data-busy");
      }, 0);
    });
  });
  window.addEventListener("pageshow", function (e) { if (e.persisted) { resetBusy(); } });

  // --- values that would otherwise need inline styles (blocked by CSP) ---
  document.querySelectorAll("[data-width]").forEach(function (el) {
    var w = parseFloat(el.getAttribute("data-width"));
    if (isNaN(w)) { return; }
    el.style.width = Math.max(0, Math.min(100, w)) + "%";
  });
  document.querySelectorAll("[data-left]").forEach(function (el) {
    var l = parseFloat(el.getAttribute("data-left"));
    if (!isNaN(l)) { el.style.left = Math.max(0, Math.min(100, l)) + "%"; }
  });

  // --- bring the first validation error into view ---
  var firstError = document.querySelector(".field.has-error, .alert-error");
  if (firstError && firstError.scrollIntoView) {
    firstError.scrollIntoView({ block: "center" });
  }
})();
