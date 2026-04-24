const { chromium } = require('playwright');

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto('http://localhost:3000/gre-vocab/study');
  
  // Wait for loading to finish
  await page.waitForSelector('.gv-card-inner', { timeout: 10000 });
  
  const innerDisplay = await page.$eval('.gv-card-inner', el => window.getComputedStyle(el).display);
  const frontDisplay = await page.$eval('.gv-card-front', el => window.getComputedStyle(el).display);
  const indicatorOpacity = await page.$eval('.gv-swipe-indicator', el => window.getComputedStyle(el).opacity);
  const indicatorPosition = await page.$eval('.gv-swipe-indicator', el => window.getComputedStyle(el).position);
  
  console.log(`gv-card-inner display: ${innerDisplay}`);
  console.log(`gv-card-front display: ${frontDisplay}`);
  console.log(`gv-swipe-indicator opacity: ${indicatorOpacity}, position: ${indicatorPosition}`);
  
  await browser.close();
})();
