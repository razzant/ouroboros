# The #5282 loopback transport, with only the Main history/receipt and live-row paths.
require 'socket'
require 'json'
require 'uri'
require 'time'
require 'digest'
require 'base64'

ROOT = File.realpath(ARGV.fetch(0))
WEB = File.realpath(ARGV.fetch(1))
SHA = ARGV.fetch(2)
SCOPE = '0123456789abcdef'
HOLD = 12.0
PROJECT = {id: 'fixture-survey', name: 'Map survey', chat_id: 7001, lifecycle: 'active'}.freeze
LOCK = Mutex.new
LOG = Mutex.new
PEERS = {}
SEEN = {main: 32}
MIME = {'.html'=>'text/html', '.js'=>'text/javascript', '.css'=>'text/css', '.svg'=>'image/svg+xml', '.png'=>'image/png', '.webp'=>'image/webp', '.woff'=>'font/woff', '.woff2'=>'font/woff2', '.json'=>'application/json', '.ico'=>'image/x-icon'}.freeze

def note(kind, **data)
  LOG.synchronize do
    File.open(File.join(ROOT, 'server.jsonl'), 'a') do |f|
      f.puts JSON.generate({kind: kind, wall_ms: Time.now.to_f * 1000}.merge(data))
    end
  end
end

def row(i, text, **facts)
  ts = Time.at(1795570000 + i).utc.iso8601(6)
  {chat_id: 1, role: 'assistant', text: text, ts: ts, markdown: false, is_progress: false,
   task_id: '', history_id: "chat:#{i}", history_position: {source: 'chat', offset: i},
   row_address: "row:1@#{ts}##{Digest::SHA256.hexdigest(text)[0, 12]}"}.merge(facts)
end

ROWS = (1..31).map { |i| row(i, "Synthetic survey notebook entry #{i}.") }
ROWS << row(32, 'The old map says Friday.')

# RFC 6455 handshake and small server frames as used by the earlier witness.
def frame(peer, content, opcode = 1)
  n = content.bytesize
  raise 'frame too large' if n > 65535
  prefix = n < 126 ? [0x80 | opcode, n].pack('CC') : [0x80 | opcode, 126, n].pack('CCn')
  peer.write(prefix + content.b)
end

def socket(peer, key)
  accept = Base64.strict_encode64(Digest::SHA1.digest(key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'))
  peer.write("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: #{accept}\r\n\r\n")
  id = peer.object_id
  LOCK.synchronize do
    PEERS[id] = peer
    frame(peer, JSON.generate(type: 'connection_profile', profile_scope: SCOPE))
    note('ws_open', socket: id)
  end
  while (prefix = peer.read(2)) && prefix.bytesize == 2
    op, size = prefix.unpack('CC')
    n = size & 127
    break if n == 127 || (size & 128).zero?
    n = (peer.read(2) || '').unpack1('n') if n == 126
    break if !n || n > 8192
    mask, body = peer.read(4)&.bytes, peer.read(n)
    break unless mask&.length == 4 && body&.bytesize == n
    break if (op & 15) == 8
    next unless [1, 9].include?(op & 15)
    plain = body.bytes.each_with_index.map { |b, i| b ^ mask[i % 4] }.pack('C*')
    if (op & 15) == 9
      LOCK.synchronize { frame(peer, plain, 10) }
    else
      # Record that a client tried an operation without storing its body.
      kind = JSON.parse(plain)['type']
      note('client_operation', socket: id, type: kind)
    end
  end
ensure
  LOCK.synchronize { PEERS.delete(id); note('ws_close', socket: id) } if id
end

def publish
  LOCK.synchronize do
    return if ROWS.length > 32
    # Hidden from the socket. A late history read must also see a same-identity edit.
    ROWS[-1] = row(32, 'The old map now says Monday.')  # Keep the slot; derive a new address for the revised words.
    ROWS << row(33, 'Map survey completed.', role: 'system', system_type: 'project_completion_summary',
                project_id: PROJECT[:id], project_name: PROJECT[:name], project_chat_id: PROJECT[:chat_id],
                task_id: 'fixture-finished', task_name: 'Survey routes', status: 'completed', outcome_final: true,
                completion_answer: 'Survey result: twelve routes checked.', delivery_id: 'project-completion:fixture-finished')
    ROWS << row(34, 'New reply: the north route is clear.')
    note('publish', revision: ROWS.length, sockets: PEERS.keys)
    ROWS.last(2).each do |r|
      key = r[:history_id] == 'chat:33' ? 'result' : 'reply'
      payload = r.reject { |k, _| [:history_id, :history_position, :text].include?(k) }.merge(
        type: 'chat', content: r[:text], stored_history_id: r[:history_id], main_visible_revision: r[:history_position][:offset])
      PEERS.each do |id, peer|
        frame(peer, JSON.generate(payload))
        note('ws_write', key: key, socket: id, address: r[:row_address])
      end
    end
  end
end

def read_api(path, method, query, body)
  case path
  when '/api/onboarding'
    [204, nil]
  when '/api/onboarding/bootstrap'
    [200, JSON.parse(File.read(File.join(WEB, 'tests/fixtures/onboarding_bootstrap.json'))).merge('freshInstall'=>false, 'setupRequired'=>false)]
  when '/api/chat/history'
    args = URI.decode_www_form(query.to_s).to_h
    snapshot = LOCK.synchronize { ROWS.dup }
    cursor = args['cursor']
    from = cursor.to_s[/\Aafter:(\d+)\z/, 1]&.to_i || 0
    if args['around'] || ![nil, '', 'page:recent', "after:#{from}"].include?(cursor) || from > snapshot.length || args.fetch('chat_id', '1') != '1'
      note('history_refused', args: args)
      return [400, {reason_code: 'history_cursor_invalid', messages: []}]
    end
    upper = snapshot.length
    messages = snapshot.drop(from)
    details = {request: Thread.current.object_id, query: args, revision: upper, from: from,
               contains_pair: %w[chat:33 chat:34].all? { |id| messages.any? { |r| r[:history_id] == id } },
               edit_address: upper > 32 && from < 32 ? snapshot[31][:row_address] : nil,
               contains_edit: upper > 32 && from < 32}
    note('history_request', **details)
    sleep(HOLD) if upper > 32  # Gate every post-insertion variant, including explicit open and cursorful reads.
    response = {profile_scope: SCOPE, messages: messages, progress: [], page_cursor: 'page:recent',
                after_cursor: "after:#{upper}", next_cursor: nil, has_more: false,
                window: {complete: true, truncated_by: [], latest_message: snapshot.last.slice(:history_id, :row_address, :ts)},
                coverage: {v: 1, view: 'native-fixture', upper: {chat: upper, progress: 0}, spans: {
                  chat: {chain: 'fixture', from: from, to: upper, gaps: []}, progress: {chain: 'fixture', from: 0, to: 0, gaps: []}}}}
    [200, response, details]
  when '/api/state'
    [200, {sha: SHA, profile_scope: SCOPE, ready: true, supervisor_ready: true, projects: [PROJECT],
           project_chat_ids: [PROJECT[:chat_id]], active_chat_activities: [], active_chat_activities_complete: true,
           main_visible_revision: LOCK.synchronize { ROWS.length }, current_questions: [], current_questions_complete: true,
           main_attention: [], main_attention_complete: true, paused_task_rows: []}]
  when '/api/projects'
    [200, {projects: [PROJECT], complete: true, profile_scope: SCOPE}]
  when '/api/ui/preferences'
    wanted = method == 'POST' ? JSON.parse(body || '{}')['main_seen_revision'] : nil
    seen = LOCK.synchronize do
      SEEN[:main] = [SEEN[:main], [wanted, ROWS.length].min].max if wanted.is_a?(Integer)
      SEEN[:main]
    end
    note('receipt', requested: wanted, seen: seen) if method == 'POST'
    [200, {profile_scope: SCOPE, main_seen_revision: seen, project_seen_revision: {}, read_ahead_revisions: {}}]
  when '/api/health'
    [200, {ok: true, ready: true, version: 'fixture', sha: SHA}]
  else
    [200, {ok: true, profile_scope: SCOPE, items: [], settings: {}, _meta: {}}]
  end
end

def handle(peer)
  line = peer.gets
  return unless line
  method, raw, _http = line.split(' ', 3)
  return unless %w[GET HEAD POST].include?(method) && raw&.start_with?('/')
  path, query = raw.split('?', 2)
  headers = {}
  while (line = peer.gets) && line != "\r\n"
    k, v = line.split(':', 2)
    headers[k.downcase] = v.to_s.strip
  end
  return unless headers['host'] == "127.0.0.1:#{PORT}"
  len = headers.fetch('content-length', '0').to_i
  return unless len.between?(0, 65536)
  body = len.positive? ? peer.read(len) : nil
  if path == '/ws' && method == 'GET' && headers['upgrade'].to_s.downcase == 'websocket' && headers['sec-websocket-key']
    return socket(peer, headers['sec-websocket-key'])
  end
  details = nil
  type = 'application/json'
  if path.start_with?('/api/')
    note('api_request', path: path, method: method)
    if method == 'POST' && path != '/api/ui/preferences'
      note('unexpected_post', path: path)
      status, object = 405, {ok: false}
    else
      status, object, details = read_api(path, method, query, body)
    end
    content = object ? JSON.generate(object) : ''
  else
    name = path == '/' ? 'index.html' : URI::DEFAULT_PARSER.unescape(path.delete_prefix('/static/').delete_prefix('/'))
    file = File.expand_path(name, WEB)
    unless %w[GET HEAD].include?(method) && file.start_with?(WEB + '/') && File.file?(file)
      note('missing_static', path: path)
      peer.write("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
      return
    end
    type = MIME.fetch(File.extname(file), 'application/octet-stream')
    status, content = 200, File.binread(file)
    if name == 'index.html'
      original = Digest::SHA256.hexdigest(content)
      content = content.sub('<head>', '<head><meta name="ouroboros-chat-preview-scope" content="'+SCOPE+'">')
      note('document', source: original, served: Digest::SHA256.hexdigest(content))
    end
  end
  reason = {200=>'OK', 204=>'No Content', 400=>'Bad Request', 405=>'Method Not Allowed'}.fetch(status)
  details = nil if method == 'HEAD'
  csp = "default-src 'self' data: blob:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self' ws://127.0.0.1:#{PORT}; object-src 'none'; frame-src 'none'; form-action 'none'; base-uri 'none'"
  # Stamp the release *before* any byte carrying a row could reach the renderer.
  note('history_release_begin', **details, bytes: content.bytesize) if details
  proof = details && details[:contains_pair] && details[:contains_edit] ?
    "X-Mainfresh-Coverage: #{details[:revision]} #{details[:edit_address]}\r\n" : ''
  peer.write("HTTP/1.1 #{status} #{reason}\r\nContent-Type: #{type}\r\nContent-Length: #{content.bytesize}\r\nCache-Control: no-store\r\nConnection: close\r\nContent-Security-Policy: #{csp}\r\n#{proof}\r\n")
  peer.write(content) unless method == 'HEAD'
  note('history_release_end', **details, bytes: content.bytesize) if details
rescue IOError, SystemCallError, ArgumentError => e
  note('connection_error', type: e.class.name, request: Thread.current.object_id)
ensure
  peer.close
end

server = TCPServer.new('127.0.0.1', 0)
PORT = server.addr[1]
File.write(File.join(ROOT, 'port'), PORT.to_s)
note('listening', ruby: RUBY_VERSION, delay_s: HOLD)
Thread.new do
  sleep(0.04) until File.file?(File.join(ROOT, 'publish'))
  publish
end
loop { Thread.new(server.accept) { |peer| handle(peer) } }
