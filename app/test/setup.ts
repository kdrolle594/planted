import 'fake-indexeddb/auto'
import '@testing-library/jest-dom/vitest'
import { afterEach } from 'vitest'
import { cleanup } from '@testing-library/react'

afterEach(() => cleanup())

// Screens show photos through object URLs. Node's own URL.createObjectURL only
// accepts Node Blobs, and photos read back from fake-indexeddb are plain clones,
// so tests use a stand-in. (Real browsers store and return real Blobs.)
URL.createObjectURL = () => 'blob:test'
URL.revokeObjectURL = () => {}
