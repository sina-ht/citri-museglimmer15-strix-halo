require_relative 'strixhalo/base'
require_relative 'strixhalo/core'
require_relative 'strixhalo/models'
require_relative 'strixhalo/images'
require_relative 'strixhalo/muse_chat'
require_relative 'strixhalo/muse_prompt_cache'

class Citri::Engine::MuseGlimmer15::StrixHalo
  include Citri::OpenAI

  def self.valid_options
    {
      '-m, --model SPEC' => "#{Models::DEFAULT} or unsloth:UD-QUANT (#{Models::UNSLOTH_QUANTS.join(', ')}), downloaded from the Hugging Face Hub, or a local GGUF (default #{Models::DEFAULT})",
      '--disable-recode' => 'Run a main model whose Q4_K matrices cannot be recoded for the faster kernels (default: the preset\'s)',
      '--context-size N' => 'Context capacity in tokens (default 262144, or less to fit in GPU memory)',
      '--gpu INDEX' => 'Vulkan GPU index (default: a Strix Halo RDNA 3.5 GPU, else another RDNA3 Radeon)',
      '--draft FILE' => 'Use this DFlash drafter GGUF (default: the preset\'s)',
      '--disable-draft' => 'Decode without a drafter',
      '--mmproj FILE' => 'Accept images, encoded with this vision projector GGUF (default: the preset\'s)',
      '--disable-vision' => 'Accept no images',
      '--model-id NAME' => 'Model ID reported by the API (default: the GGUF general.name)',
      '--max-output-tokens N' => 'Output token cap (default remaining context)',
      '--seed N' => 'Sampling seed (default random per request)',
      '--reasoning LEVEL' => "Reasoning strength: #{MuseSampling::EFFORTS.join(', ')} (default #{MuseSampling::DEFAULT_EFFORT})",
      '--chat-template-kwargs JSON' => 'Variables of the chat template, which requests can override, e.g. \'{"current_date":""}\' for no date',
      '--temperature N' => 'Sampling temperature (default from the GGUF, 1.0; 0 for greedy)',
      '--reasoning-temperature N' => 'Temperature of messages to self (defaults to --temperature)',
      '--top-p P' => 'Nucleus probability (default from the GGUF, 0.95)',
      '--top-k K' => 'Candidate count from 1 to 64 (default from the GGUF, 64)',
      '--min-p P' => 'Minimum probability relative to the most likely token (default 0)',
      '--presence-penalty N' => 'Presence penalty for recent tokens (default 0)',
      '--repetition-penalty N' => 'Repetition penalty for recent tokens (default 1)',
      '--enable-tolerant-tool-calls' => 'Rescue broken function calls where possible (default: return them as text)',
      '--enable-progress-report' => 'Report prompt processing and decoding progress to stderr (llama-server style, default off)',
      '--parallel N' => 'Requests that take turns; more wait (default 1)',
      '--gpu-sessions N' => 'Sessions kept in GPU memory (default: as many as fit beside the image encoder)',
      '--cache-sessions N' => 'Deprecated, has no effect: --cache-size alone limits the prompt cache',
      '--cache-storage MODE' => 'Prompt cache storage: file or ram (default ram)',
      '--cache-size MIB' => 'Prompt cache budget in MiB (default 4096)'
    }
  end

  attr_reader :model_id, :context_size, :default_seed, :max_output_tokens, :parallel

  # Options arrive as strings from the command line; Ruby callers may pass
  # numbers and symbols.
  # share_drafter: true makes the drafter share GPU memory with prefill even
  # when everything fits (for tests).
  def initialize(model: Models::DEFAULT, context_size: nil, gpu: nil, draft: nil, vision: nil, mmproj: nil, model_id: nil, max_output_tokens: nil, seed: nil,
                 reasoning: MuseSampling::DEFAULT_EFFORT, chat_template_kwargs: {}, temperature: nil, reasoning_temperature: nil, top_p: nil, top_k: nil,
                 min_p: nil, presence_penalty: nil, repetition_penalty: nil, parallel: 1, gpu_sessions: nil, cache_sessions: nil, cache_storage: :ram, cache_size: 4096,
                 tolerant_tool_calls: false, progress_report: false, recode: nil, share_drafter: false)
    explicit = !context_size.nil?
    @context_size = integer('context-size', context_size) if explicit
    raise ArgumentError, 'draft must be a file, enabled or disabled' unless [nil, true, false].include?(draft) || draft.is_a?(String)
    raise ArgumentError, 'vision must be enabled or disabled' unless [nil, true, false].include?(vision)
    raise ArgumentError, 'tolerant-tool-calls must be enabled or disabled' unless [true, false].include?(tolerant_tool_calls)
    @tolerant_tool_calls = tolerant_tool_calls
    raise ArgumentError, 'progress-report must be enabled or disabled' unless [true, false].include?(progress_report)
    @progress_report = progress_report
    raise ArgumentError, 'recode must be enabled or disabled' unless [nil, true, false].include?(recode)
    model, draft, mmproj, recode = Models.resolve(model, draft, vision, mmproj, recode)
    gpu_index = integer('gpu', gpu) if gpu
    raise ArgumentError, 'GPU index must be nonnegative' if gpu_index&.negative?
    raise ArgumentError, 'draft file not found' if draft && !File.file?(draft)
    raise ArgumentError, 'mmproj file not found' if mmproj && !File.file?(mmproj)
    unless MuseSampling::EFFORTS.include?(reasoning)
      raise ArgumentError, "Muse Glimmer reasoning must be one of #{MuseSampling::EFFORTS.join(', ')}"
    end
    @template_kwargs = {'reasoning_effort' => reasoning}.merge(template_kwargs(chat_template_kwargs))
    MuseChat.template_kwargs(@template_kwargs) # Refuses bad values before the model loads.
    @max_output_tokens = integer('max-output-tokens', max_output_tokens) if max_output_tokens
    raise ArgumentError, 'max-output-tokens must be positive' if @max_output_tokens && !@max_output_tokens.positive?
    @default_seed = integer('seed', seed) if seed
    @parallel = integer('parallel', parallel)
    raise ArgumentError, 'parallel must be positive' unless @parallel.positive?
    gpu_sessions = integer('gpu-sessions', gpu_sessions) if gpu_sessions
    raise ArgumentError, 'gpu-sessions must be positive' if gpu_sessions && !gpu_sessions.positive?
    warn 'warning: --cache-sessions is deprecated and has no effect; --cache-size limits the prompt cache' if cache_sessions
    storage = cache_storage.to_sym
    raise ArgumentError, 'cache-storage must be file or ram' unless %i[file ram].include?(storage)
    budget = integer('cache-size', cache_size)
    raise ArgumentError, 'cache-size must be nonnegative' if budget.negative?
    @sampling_options = {temperature: temperature, reasoning_temperature: reasoning_temperature, top_p: top_p, min_p: min_p,
                         presence_penalty: presence_penalty, repetition_penalty: repetition_penalty}
                        .compact.transform_values { |v| Float(v) }
    @sampling_options[:top_k] = integer('top-k', top_k) if top_k
    @model = GGUF.new(model, recode: recode)
    raise ArgumentError, 'expected a muse-glimmer checkpoint' unless @model.metadata['general.architecture'] == 'muse-glimmer'
    maximum = @model.metadata.fetch('muse-glimmer.context_length')
    raise ArgumentError, "context size must be between 1 and #{maximum}" if explicit && !@context_size.between?(1, maximum)
    requested = explicit ? @context_size : [DEFAULT_CONTEXT, maximum].min
    @defaults = MuseSampling.new(model: @model, draft: draft, **@sampling_options)
    @model_id = model_id || @model.metadata.fetch('general.name', File.basename(model, '.gguf'))
    @draft = draft
    @vocab = Vocab.open(model)
    specials = Vocab.specials(@vocab)
    @special_sizes = specials.to_h { |id, text, _| [id, text.bytesize] }
    # Longest first, the order in which llama.cpp matches them.
    @specials = Chat.index_specials(specials.sort_by { |_, text, _| -text.bytesize })
    @message_start, @message_body, @message_end, @turn_end = %w[<|start|> <|message|> <|eom|> <|eot|>].map { |s| Vocab.tokens(@vocab, s, true, false).fetch(0) }
    @image_token = Vocab.tokens(@vocab, MuseChat::IMAGE_TOKEN, true, false).fetch(0)
    @images = Images.new(mmproj, @vocab, @model.metadata.fetch('muse-glimmer.embedding_length')) if mmproj
    build, sessions = plan_memory(draft, gpu_index, requested, explicit, share_drafter, gpu_sessions)
    if build.share && @parallel > 1
      raise ArgumentError, '--parallel needs a drafter that stays in GPU memory: lower --context-size or pass --disable-draft'
    end
    @context_size = build.capacity
    @cache = MusePromptCache.new(@model, @vocab, @context_size, draft: draft, gpu_index: gpu_index, ram_mib: budget, storage: storage,
                                 images: @images, image_token: @image_token, share_drafter: build.share, build: build,
                                 gpu_sessions: sessions)
    @cache.allocate(@defaults)
    if @images && (room = @cache.room_for_images) < @images.gpu_bytes
      @vision_off = "images are off: the image encoder needs #{@images.gpu_bytes / 2**20} MiB of GPU memory and " \
                    "#{room / 2**20} MiB can be made free"
      warn "warning: #{@vision_off}"
      @cache.disable_images
      @images.close
      @images = nil
    end
  end

  DEFAULT_CONTEXT = 262_144

  # The graphs that fit any request (MusePromptCache.plan), with a warning
  # when the drafter shares GPU memory or the context is smaller than asked,
  # and the number of sessions that the GPU holds.
  def plan_memory(draft, gpu_index, requested, explicit, share_drafter, gpu_sessions)
    draft_model = GGUF.new(draft) if draft
    available = Compute.vram_available(gpu_index)
    max_alloc = Compute.max_allocation_size(gpu_index)
    build, how = MusePromptCache.plan(@model, draft_model, requested, explicit: explicit, available: available)
    if share_drafter && !build.share
      build = MusePromptCache.build(@model, draft_model, build.capacity, share: true)
      how = :shared
    end
    case how
    when :shared
      warn "warning: the drafter shares GPU memory with prefill to fit a context of #{build.capacity} tokens; " \
           'first tokens come about 0.2 s later'
    when :reduced
      warn "warning: the context is #{build.capacity} tokens, not #{requested}, to fit in GPU memory " \
           "(#{available / 2**20} MiB free)#{'; the drafter shares GPU memory with prefill' if build.share}"
    end
    encoder = @images ? @images.gpu_bytes : 0
    sessions, = build.sessions_in(available - MusePromptCache::MARGIN, encoder,
                                  max_alloc: max_alloc, max_slot_bytes: build.max_slot_bytes, staging_peak: build.staging_peak)
    if gpu_sessions
      _, most = build.sessions_in(available, encoder,
                                  max_alloc: max_alloc, max_slot_bytes: build.max_slot_bytes, staging_peak: build.staging_peak)
      if gpu_sessions > most
        raise ArgumentError, "GPU memory is full: with a context of #{build.capacity} tokens, #{most} of the #{gpu_sessions} " \
                             "--gpu-sessions fit, at #{build.session_bytes / 2**20} MiB each"
      end
      sessions = gpu_sessions
    end
    [build, sessions]
  end
  private :plan_memory

  # The prompt cache, for the core's session files (POST /slots).
  def prompt_cache = @cache

  def close
    @cache&.close
    @images&.close
    Vocab.close(@vocab) if @vocab
  end

  def properties
    {model_path: File.basename(@model.path),
     modalities: {vision: !!@images, audio: false, video: false},
     chat_template: @model.metadata['tokenizer.chat_template'],
     chat_template_caps: {reasoning_effort_levels: MuseSampling::EFFORTS},
     default_generation_settings: {n_ctx: @context_size, params: {reasoning_effort: @template_kwargs['reasoning_effort'], seed: @default_seed || -1,
       n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
       top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
       presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}}}
  end

  # images: the request's image bytes by index (Images#ids), encoded only
  # if prefill reaches them. text and offset: a chat's rendered prompt, and
  # where its tokens start in it, for the prompt cache.
  Prepared = Struct.new(:ids, :sampling, :conversation, :images, :text, :offset) do
    def prompt_tokens = ids.size
  end

  # --chat-template-kwargs: JSON, or a hash from Ruby callers.
  def template_kwargs(value)
    value = JSON.parse(value) if value.is_a?(String)
    raise ArgumentError, 'chat-template-kwargs must be a JSON object' unless value.is_a?(Hash)
    value.transform_keys(&:to_s)
  rescue JSON::ParserError
    raise ArgumentError, 'chat-template-kwargs must be a JSON object'
  end

  def prepare(request)
    data = request.data
    if request.chat
      # As in llama.cpp, a request's variables replace the command line's one
      # by one, and its reasoning_effort field replaces both.
      kwargs = data.fetch('chat_template_kwargs', {})
      raise ArgumentError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
      kwargs = @template_kwargs.merge(kwargs)
      kwargs['reasoning_effort'] = data['reasoning_effort'] if data['reasoning_effort']
    end
    sampling = MuseSampling.new(model: @model, draft: @draft, **@sampling_options.merge(request.sampling))
    conversation = MuseChat.new(data['messages'], data.fetch('tools',[]), data.fetch('tool_choice','auto'), kwargs) if request.chat
    text = request.chat ? conversation.prompt : data['prompt']
    raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
    return Prepared.new(Vocab.tokens(@vocab, text), sampling, nil, {}) unless request.chat
    # Only what follows the beginning of an earlier prompt needs tokenizing.
    known, size = request.reuse ? @cache.known_tokens(text) : [[], 0]
    ids = known + Chat.tokens(@vocab, @specials, text, start: size)
    limit = ids.index(@image_token) unless conversation.images.empty?
    ids, images = with_images(ids, conversation.images)
    offset = Chat::Offsets.new(@vocab, @special_sizes, text, ids, known: known.size, size: size, limit: limit)
    Prepared.new(ids, sampling, conversation, images, text, offset)
  end

  # A Muse Glimmer turn is a series of messages, each a header naming its
  # recipient, <|message|>, and a body ending at <|eom|> (or <|eot|>, which
  # ends generation). Messages to self are reasoning, to commentary or the
  # user content, and to a tool (with tools in a chat) function calls. Raw
  # completions stream every token.
  def complete(prepared, request, limit, timings)
    ids, conversation, stops = prepared.ids, prepared.conversation, request.stops
    output = nil
    header = conversation ? +''.b : nil
    call_bytes = nil
    call_recipient = nil
    calls = 0
    decode_start_time = nil
    decode_last_report_time = nil
    decode_last_report_n = 0
    if @progress_report
      previous = timings.on_progress
      timings.on_progress = lambda do |fields|
        previous&.call(fields)
        report_progress(fields)
        decode_start_time = clock if fields[:processed] == fields[:total]
      end
    end
    text = proc { |field| Output.new(stops) { |s| yield field, s } }
    output = text.call(:content) unless conversation
    finish = lambda do
      if call_bytes
        body = call_bytes.force_encoding('UTF-8').scrub
        if (call = conversation.parse_call(body, call_recipient))
          body = ''
          found = [call]
        elsif @tolerant_tool_calls
          found, body = conversation.parse_calls(body, call_recipient) || [[], body]
        else
          found = []
        end
        # A call cut off by the token limit is not the model's mistake.
        if found.empty? && timings.predicted_n < limit
          warn "citri: unreadable call to #{call_recipient}, returned as text: #{body.inspect}" \
               "#{' (--enable-tolerant-tool-calls can rescue some broken calls)' unless @tolerant_tool_calls}"
        end
        if found.empty? || !body.empty?
          content = text.call(:content)
          throw :stop, 'stop' unless content.write(body)
          content.finish
        end
        found.each do |tool_call|
          yield :tool_calls, [tool_call.merge(index: calls)]
          calls += 1
        end
        call_bytes = nil
      end
      output&.finish
      output = nil
    end
    reason = with_images_of(prepared) { catch(:stop) do
      # Every chat starts with a system message, which ends at the first <|eot|>:
      # the text of messages has none.
      system_end = ids.index(@turn_end)&.succ if conversation
      @cache.generate(ids, limit, sampling: prepared.sampling, seed: request.seed, reuse: request.reuse, system_end: system_end,
                      text: prepared.text, offset: prepared.offset, timings: timings) do |id|
        timings.record_token
        if @progress_report
          now = clock
          decode_start_time ||= now
          interval = decode_last_report_time ? now - decode_last_report_time : now - decode_start_time
          if interval >= 3000.0
            stats = timings.to_h
            window_ms = decode_last_report_time ? now - decode_last_report_time : now - decode_start_time
            window_steps = decode_last_report_time ? timings.predicted_n - decode_last_report_n : timings.predicted_n
            tg_3s = window_ms.positive? ? 1000.0 * window_steps / window_ms : 0.0
            warn format("n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s", timings.predicted_n, stats[:predicted_per_second], tg_3s)
            decode_last_report_time = now
            decode_last_report_n = timings.predicted_n
          end
        end
        if conversation && id == @message_body && header
          recipient = header.force_encoding('UTF-8').scrub[/\bto=(\S+)/, 1] || 'user'
          header = nil
          if %w[self commentary user].include?(recipient) || conversation.tools.empty?
            output = text.call(recipient == 'self' ? :reasoning_content : :content)
          else
            call_bytes = +''.b
            call_recipient = recipient
          end
        elsif conversation && (id == @message_end || id == @message_start)
          finish.call
          header = id == @message_start ? +''.b : nil
        elsif header
          header << Vocab.piece(@vocab, id)
        elsif call_bytes
          call_bytes << Vocab.piece(@vocab, id)
        elsif output
          throw :stop, 'stop' unless output.write(Vocab.piece(@vocab, id))
        end
      end
      finish.call
      if timings.predicted_n == limit
        'length'
      elsif calls.positive?
        'tool_calls'
      else
        'stop'
      end
    end }
    if @progress_report && timings.predicted_n > 0
      now = clock
      decode_start_time ||= now
      decode_ms = now - decode_start_time
      tg = decode_ms.positive? ? 1000.0 * [timings.predicted_n - 1, 0].max / decode_ms : 0.0
      window_ms = decode_last_report_time ? now - decode_last_report_time : decode_ms
      window_steps = decode_last_report_time ? timings.predicted_n - decode_last_report_n : timings.predicted_n
      tg_3s = window_ms.positive? ? 1000.0 * window_steps / window_ms : 0.0
      warn format("n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s", timings.predicted_n, tg, tg_3s)
    end
    reason
  end

  private

  def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)

  def report_progress(fields)
    fresh = fields[:processed] - fields[:cache]
    return unless fresh.positive?
    total = fields[:total]
    progress = total.positive? ? fields[:processed].to_f / total : 0.0
    seconds = fields[:time_ms] / 1000.0
    tokens_per_second = fields[:time_ms].positive? ? 1000.0 * fresh / fields[:time_ms] : 0.0
    warn format("prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second",
                fresh, progress, seconds, tokens_per_second)
  end

  def integer(name, value)
    value.is_a?(Integer) ? value : Integer(value, 10)
  rescue ArgumentError, TypeError
    raise ArgumentError, "#{name} must be an integer"
  end

  # Each <|patch|> of an image part becomes that image's tokens.
  # Returns the IDs with each image's tokens in place of its marker, and the
  # images' bytes by index. Images are only tokenized here; the prompt cache
  # encodes those that prefill reaches.
  def with_images(ids, images)
    return [ids, {}] if images.empty?
    raise ArgumentError, @vision_off || 'images need a server started with --mmproj' unless @images
    raise ArgumentError, 'image markers do not match the images' unless ids.count(@image_token) == images.size
    pending = {}
    expanded = images.map do |bytes|
      index, tokens = @images.ids(bytes)
      pending[index] = bytes
      tokens
    end
    [ids.flat_map { |id| id == @image_token ? expanded.shift : id }, pending]
  end

  def with_images_of(prepared, &generation)
    return yield unless @images
    @images.with(prepared.images, &generation)
  end

  # Wrap the OpenAI stream response so progress-report stderr lines and SSE
  # return_progress can both be emitted.
  def stream_response(base, chat, include_usage, live_timings, generate, progress, report)
    body = proc do |stream|
      queue = Queue.new
      gone = false
      writer = Thread.new do
        while (data = queue.pop(timeout: Citri::OpenAI::KEEPALIVE_SECONDS) || ": keepalive\n\n") != :end
          stream.write(data)
        end
      rescue SystemCallError, IOError
        gone = true
      end
      write = lambda do |data|
        raise Citri::Cancelled if gone
        queue << data
      end
      send_event = ->(obj) { write.call("data: #{JSON.generate(obj)}\n\n") }
      chunk = lambda do |field, value, finish, stats = nil|
        choice = chat ? {delta: field ? {field=>value} : {}} : {text: value || ''}
        event = base.merge(choices: [choice.merge(index: 0, finish_reason: finish)])
        event[:timings] = stats if stats
        send_event.call(event)
      end
      chunk.call(:role, 'assistant', nil) if chat
      previous = progress.on_progress
      progress.on_progress = lambda do |fields|
        previous&.call(fields)
        raise Citri::Cancelled if gone
        if report
          choice = chat ? {delta: {}} : {text: ''}
          send_event.call(base.merge(choices: [choice.merge(index: 0, finish_reason: nil)], prompt_progress: fields))
        end
      end
      begin
        reason, usage, stats = generate.call { |field,value| chunk.call(field, value, nil, live_timings && live_timings.to_h) }
      rescue Citri::Cancelled
        raise
      rescue StandardError => e
        warn "citri: #{e.full_message}"
        send_event.call(error: {type: 'server_error', message: 'Inference failed'})
        write.call("data: [DONE]\n\n")
        next
      end
      chunk.call(nil,nil,reason,stats)
      send_event.call(base.merge(choices: [], usage: usage, timings: stats)) if include_usage
      write.call("data: [DONE]\n\n")
    rescue Citri::Cancelled
      # The client closed the stream.
    ensure
      queue&.push(:end)
      writer&.join
      stream.close rescue nil
    end
    [200, {'content-type' => 'text/event-stream', 'cache-control' => 'no-cache'}, body]
  end
end
