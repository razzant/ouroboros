import type { Register } from 'claude-code'

// Loaded for one `claude -p` run with --plugin-dir; never installed. The run's whole prompt is the hidden command
// below; the hook answers it itself (no model request) with exactly one $.session.send to the session id the
// Ouroboros skill put in the environment, and prints the engine's own result. Anything it cannot do exits non-zero.
// `on` only registers (it returns nothing), so the handler catches its own errors: one thrown before the send is a
// refusal with nothing sent, one thrown once the send began is `unknown` (it may have gone; the skill never resends).
const SESSION = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/

export const register: Register = (on) => {
  on('session.start', async ($, e, next) => {
    await $.command.register({ name: 'ouroboros-letter', description: 'Send the one prepared Ouroboros letter.',
                               isHidden: true })
    return next(e)
  })
  on('command.run', { command: 'ouroboros-letter' }, async ($) => {
    let sending = false
    try {
      const to = await $.env.get('OUROBOROS_LETTER_SESSION')
      const text = await $.env.get('OUROBOROS_LETTER_TEXT')
      if (!to || !SESSION.test(to) || !text || !text.startsWith('[Message from Ouroboros')) {
        return { text: JSON.stringify({ isDelivered: false, reason: 'no prepared letter' }), exitCode: 2 }
      }
      sending = true
      const sent = await $.session.send({ to: { sessionId: to }, text })
      return { text: JSON.stringify(sent), exitCode: sent.isDelivered ? 0 : 3 }
    } catch {
      const reason = sending ? 'unknown: the hook failed while sending' : 'the hook failed before sending'
      return { text: JSON.stringify({ isDelivered: false, reason }), exitCode: sending ? 4 : 2 }
    }
  })
}
