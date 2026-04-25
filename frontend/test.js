const { chromium } = require('playwright');

(async () => {
  const baseUrl = process.env.FRONTEND_BASE_URL;
  if (!baseUrl) {
    throw new Error('FRONTEND_BASE_URL is required (example: https://your-frontend-host)');
  }

  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto(`${baseUrl}/app/dash`);
  await page.waitForSelector('.page-title', { timeout: 10000 });

  const title = await page.$eval('.page-title', el => el.textContent?.trim() || '');
  console.log(`Loaded dashboard page title: ${title}`);

  await browser.close();
})();
