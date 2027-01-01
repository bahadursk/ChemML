// Turn the assembled print_interior.html into the KDP interior PDF.
//   node tools/print_pdf.js <out.pdf> [trimWidthIn] [trimHeightIn]
// Margins: 0.75in on both sides (KDP needs >= 0.625in inside for 301-500 pages
// and >= 0.25in outside), 0.7in top and bottom, with page numbers in the footer.
const { chromium } = require('playwright');
const path = require('path');

(async () => {
  const out = process.argv[2] || '/tmp/kdp/interior.pdf';
  const w = process.argv[3] || '7.5';
  const h = process.argv[4] || '9.25';
  const src = 'file://' + path.resolve(__dirname, '../book/_build/html/print_interior.html');
  const browser = await chromium.launch({ args: ['--no-sandbox'] });
  const page = await browser.newPage();
  await page.goto(src, { waitUntil: 'load', timeout: 600000 });
  await page.emulateMedia({ media: 'print' });
  await page.pdf({
    path: out,
    width: w + 'in',
    height: h + 'in',
    printBackground: true,
    margin: { top: '0.7in', bottom: '0.7in', left: '0.75in', right: '0.75in' },
    displayHeaderFooter: true,
    headerTemplate: '<div></div>',
    footerTemplate:
      '<div style="width:100%;font-family:Georgia,serif;font-size:8pt;color:#4a5a63;' +
      'text-align:center;"><span class="pageNumber"></span></div>',
  });
  await browser.close();
  console.log('wrote ' + out);
})();
