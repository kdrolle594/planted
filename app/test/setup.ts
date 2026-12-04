import 'fake-indexeddb/auto'
import '@testing-library/jest-dom/vitest'
import { afterEach } from 'vitest'
import { cleanup, configure } from '@testing-library/react'

// Screen tests wait on IndexedDB and hash changes; 1 s is too tight on a busy machine.
configure({ asyncUtilTimeout: 3000 })

afterEach(() => cleanup())

// Screens show photos through object URLs. Node's own URL.createObjectURL only
// accepts Node Blobs, and photos read back from fake-indexeddb are plain clones,
// so tests use a stand-in. (Real browsers store and return real Blobs.)
URL.createObjectURL = () => 'blob:test'
URL.revokeObjectURL = () => {}
