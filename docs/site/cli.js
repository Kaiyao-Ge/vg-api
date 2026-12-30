// In narrow layouts keep each option with its explanation. Reuse translated column labels.
for (const table of document.querySelectorAll("main table")) {
  const titles = table.tHead.rows[0].cells;
  for (const row of table.tBodies[0].rows) {
    if (titles.length > 2) {
      for (let i = 1; i < titles.length; ++i) row.cells[i].dataset.label = titles[i].textContent;
    }
  }
  table.classList.add("commands");
}
