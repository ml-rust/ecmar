// How many 240-pixel photos fit across a page with 16-pixel gaps?
const pageWidth = 1024;
const photoWidth = 240;
const gap = 16;
const columns = Math.max(1, Math.floor((pageWidth + gap) / (photoWidth + gap)));
console.log("Columns", columns);
const photos = 14;
Math.ceil(photos / columns);
