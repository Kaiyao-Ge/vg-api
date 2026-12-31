// Exercise the production bundle with the same base path as GitHub Pages.
import { strict as assert } from 'node:assert';
import { execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';
import { chromium } from 'playwright';

// Launch the interpreter itself, not a platform shim that might leave the server running.
const python = execFileSync(process.env.PYTHON || 'python3', ['-c', 'import sys; print(sys.executable)']).toString().trim();
const server = spawn(python,
  ['-u', '-m', 'http.server', '0', '--bind', '127.0.0.1', '--directory', 'build/docs'],
  { stdio: ['ignore', 'pipe', 'ignore'] });
let browser;
try {
  const [banner] = await Promise.race([once(server.stdout, 'data'), once(server, 'exit').then(() => assert.fail('Server failed'))]);
  const origin = banner.toString().match(/http:\/\/127\.0\.0\.1:\d+/)[0];
  browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL });
  const page = await browser.newPage();
  page.setDefaultTimeout(6000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('response', r => { if (r.status() >= 400) errors.push(r.url()); });

  for (const edition of ['', 'dev/']) {
    for (const lang of ['', 'zh/']) {
      const root = origin + '/vg-api/' + edition + lang;
      const mobile = { width: 375, height: 812 };
      const desktop = { width: 1440, height: 900 };
      await page.setViewportSize(desktop);
      await page.goto(root);
      assert.equal(await page.locator('html').getAttribute('lang'), lang ? 'zh-CN' : 'en');
      await page.locator('nav').getByText(lang ? '编程指南' : 'Programming', { exact: true }).first().waitFor();
      const movie = page.locator('video');
      assert.equal(await movie.getAttribute('preload'), 'none');
      assert.equal(await movie.evaluate(el => el.autoplay), false);
      for (const [term, expected] of [
        ['rasterize', 'library/#rasterize'], ['VG_PROFILE', 'performance/'],
        ['E0203', 'errors/#e0203'], [lang ? '安装' : 'Installation', 'install/'],
        [lang ? '并行' : 'Tutorial', lang ? 'compute/' : 'tutorial/'], ['sin', 'library/#sin-cos-tan'],
        ['--target', 'cli/'], ['parallel', 'compute/'],
      ]) {
        await page.getByRole('button', { name: lang ? '搜索' : 'Search', exact: true }).click();
        const results = page.getByRole('dialog');
        await results.getByRole('textbox').fill(term);
        const href = new URL(expected, root).pathname + new URL(expected, root).hash;
        await results.locator('a[href^="' + href + '"]').first().waitFor();
        if (term === 'rasterize') {
          assert.equal(await results.getByRole('link').first().getAttribute('href'), new URL('library/', root).pathname);
        }
        await page.keyboard.press('Escape');
      }
      await page.goto(root + 'process/');
      const boxes = page.locator('.process');
      assert.equal(await boxes.count(), 5);
      for (const box of await boxes.all()) {
        await box.getByRole('button').last().click();
        const version = box.locator('.version:visible');
        await version.locator('li[data-line]').first().focus();
        assert.ok(await version.locator('.row.marked').count());
        await version.locator('.row.marked').first().focus();
        assert.ok(await version.locator('li.marked').count());
        await version.locator('summary').click();
        assert.ok(JSON.parse(await version.locator('details pre').innerText()).length);
      }
      await page.setViewportSize(mobile);
      await page.getByRole('button', { name: lang ? '菜单' : 'Menu', exact: true }).click();
      await page.locator('nav a[href="' + new URL('library/', root).pathname + '"]').click();
      await page.waitForURL(root + 'library/');
      assert.ok(await page.locator('main h3').count() > 50);
      for (const path of ['library/', 'cli/', 'spec/', 'process/', 'tutorial/']) {
        await page.goto(root + path);
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, root + path);
        if (path === 'cli/') {
          const cell = page.locator('main table tbody td:last-child').first();
          assert.ok(await cell.evaluate(td => td.getBoundingClientRect().right <= innerWidth));
        }
      }
      console.log('Checked ' + root);
    }
  }
  await page.goto(origin + '/vg-api/zh-CN/md_docs_2spec.html#s6');
  await page.waitForURL(origin + '/vg-api/zh/spec/#s6');
  await page.locator('#s6').waitFor({ state: 'attached' });
  await page.locator('.title-wrapper select').selectOption({ index: 1 });
  await page.waitForURL(origin + '/vg-api/dev/zh/spec/#s6');
  assert.deepEqual(errors, []);
} finally {
  await browser?.close();
  server.kill();
}
