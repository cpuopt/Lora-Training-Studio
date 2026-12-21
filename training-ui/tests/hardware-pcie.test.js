const test = require('node:test');
const assert = require('node:assert/strict');
const { parsePcieStats } = require('../lib/hardware');

test('PCIe throughput is keyed by GPU index and preserves zero and unsupported counters', () => {
    const rates = parsePcieStats('# gpu rxpci txpci\r\n# Idx MB/s MB/s\r\n  3 16053 3506\r\n 0 0 -\r\n2 N/A 1\r\n');
    assert.equal(rates.size, 3);
    assert.deepEqual(rates.get(3), { pcieRxMBps: 16053, pcieTxMBps: 3506 });
    assert.deepEqual(rates.get(0), { pcieRxMBps: 0, pcieTxMBps: null });
    assert.deepEqual(rates.get(2), { pcieRxMBps: null, pcieTxMBps: 1 });
    assert.equal(parsePcieStats('Not supported').size, 0);
});
