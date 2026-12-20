const { createRequire } = require('node:module');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');

async function recognize(ocrHome, language) {
  const projectRequire = createRequire(join(ocrHome, 'package.json'));
  const { createWorker, OEM, PSM } = projectRequire('tesseract.js');
  const worker = await createWorker(language, OEM.LSTM_ONLY, {
    langPath: join(ocrHome, 'tessdata'),
    gzip: false,
    cacheMethod: 'none',
  });
  try {
    await worker.setParameters({ tessedit_pageseg_mode: PSM.AUTO, user_defined_dpi: '300' });
    const { data } = await worker.recognize(readFileSync(0));
    process.stdout.write(data.text);
  } finally {
    await worker.terminate();
  }
}

recognize(process.argv[2], process.argv[3]).catch((error) => {
  process.stderr.write(`${error.message}\n`);
  process.exitCode = 1;
});
