// Batch OCR with tesseract.js. Usage: node ocr.js list.json out.json [tessdata_dir]
const { createWorker } = require('tesseract.js');
const fs = require('fs');
(async () => {
  const list = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
  const tessdata = process.argv[4] || process.env.TESSDATA_DIR;
  const opts = tessdata ? { langPath: tessdata, gzip: false, cacheMethod: 'none' } : {};
  const worker = await createWorker(['tha', 'eng'], 1, opts);
  await worker.setParameters({ tessedit_pageseg_mode: '4' });
  const out = {};
  for (const p of list) {
    const t = Date.now();
    try {
      const { data } = await worker.recognize(p);
      out[p] = [data.text || '', (data.confidence || 0) / 100, (Date.now() - t) / 1000];
    } catch (e) { out[p] = ['', 0, (Date.now() - t) / 1000]; }
  }
  fs.writeFileSync(process.argv[3], JSON.stringify(out));
  await worker.terminate();
})();
