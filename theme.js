(function () {
  var b = document.querySelector(".theme-toggle"), root = document.documentElement;
  if (!b) return;
  function cur() { return root.getAttribute("data-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"); }
  function label() { b.textContent = cur() === "dark" ? "Light" : "Dark"; }
  b.addEventListener("click", function () {
    var n = cur() === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", n);
    try { localStorage.setItem("theme", n); } catch (e) {}
    label();
  });
  label();
})();
