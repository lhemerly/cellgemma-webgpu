const key = "cellgemma:workbench-view";
const choices = [...document.querySelectorAll('input[name="view-mode"]')];
const root = document.documentElement;
const loader = document.getElementById("loader-panel");
const loaderButton = document.getElementById("btn-toggle-loader");
const list = document.getElementById("mol-list");
const mode = (value) => (value === "advanced" ? "advanced" : "basic");

function apply(value) {
  root.dataset.view = mode(value);
  for (const choice of choices) choice.checked = choice.value === root.dataset.view;
}
try {
  apply(localStorage.getItem(key));
} catch {
  apply("basic");
}
for (const choice of choices) {
  choice.addEventListener("change", () => {
    if (!choice.checked) return;
    if (choice.value === "basic") {
      const compare = document.querySelector("#chart-tabs [data-chart='compare'].active");
      if (compare) document.querySelector("#chart-tabs [data-chart='volcano']").click();
    }
    apply(choice.value);
    try { localStorage.setItem(key, root.dataset.view); } catch { /* view still works */ }
  });
}

document.getElementById("bench-open-setup").addEventListener("click", (event) => {
  event.preventDefault();
  if (loader.hidden) loaderButton.click();
  loaderButton.focus();
});
new MutationObserver(() => {
  loaderButton.setAttribute("aria-expanded", String(!loader.hidden));
}).observe(loader, { attributes: true, attributeFilter: ["hidden"] });

document.getElementById("btn-use-reagent").addEventListener("click", () => {
  const dose = document.getElementById("dose-number");
  if (!dose.reportValidity() || !(Number(dose.value) > 0)) return;
  document.getElementById("btn-clear-stack").click();
  document.getElementById("btn-add-sm").click();
});

function decorateRows() {
  for (const row of list.querySelectorAll(".mol-item:not([role])")) {
    row.setAttribute("role", "button");
    row.setAttribute("aria-pressed", String(row.classList.contains("active")));
    row.tabIndex = 0;
  }
}
decorateRows();
new MutationObserver(decorateRows).observe(list, { childList: true });
list.addEventListener("keydown", (event) => {
  const row = event.target.closest(".mol-item");
  if (!row || !["Enter", " "].includes(event.key)) return;
  event.preventDefault();
  row.click();
  decorateRows();
  list.querySelector(".mol-item.active")?.focus();
});
