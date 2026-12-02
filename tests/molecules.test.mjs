import assert from 'node:assert/strict';
import test from 'node:test';
import { CURATED_MOLECULES } from '../web/js/molecules.js';

test('panobinostat matches the CellGemma model card Tahoe example', () => {
  const preset = CURATED_MOLECULES.find(molecule => molecule.id === 'panobinostat');
  // https://huggingface.co/google/cellgemma-e4b#getting-started
  assert.equal(preset.smiles, 'Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1');
});
