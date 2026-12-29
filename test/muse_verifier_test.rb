require 'minitest/autorun'
require_relative '../lib/citri/engine/museglimmer15/strixhalo/muse_verifier'

class MuseVerifierTest < Minitest::Test
  M = Citri::Engine::MuseGlimmer15::StrixHalo
  MODES = M::MuseVerifierGraph::WIDTH_MODES

  class Probe < M::MuseVerifier
    attr_reader :calls, :position, :tokens

    def initialize(batch: 512, capacity: 4096, wide: true)
      @batch, @capacity, @position, @tokens, @wide, @calls = batch, capacity, 0, [], wide, []
    end

    def widest = @wide ? 16 : 8

    private

    def forward(ids, mode, head, pad: ids.size)
      raise 'prefill must not run the head' if head
      @calls << [ids.size, mode, pad]
      @position += ids.size
    end
  end

  def test_short_tail_uses_sixteen_rows_when_wide
    (1...M::MuseVerifier::TAIL_BATCH).each do |n|
      probe = Probe.new(wide: true)
      yielded = []
      probe.prefill((1..n).to_a, tails: true) { |pos, count| yielded << [pos, count] }
      expected = (1..n).each_slice(16).map do |chunk|
        width = chunk.size > 8 ? 16 : chunk.size
        [chunk.size, width == 1 ? 0 : MODES.fetch(width), width]
      end
      assert_equal expected, probe.calls, "n=#{n}"
      assert_equal n, probe.position
      assert_equal (1..n).to_a, probe.tokens
      assert_equal n, yielded.sum(&:last)
      pos = 0
      yielded.each do |first, count|
        assert_equal pos, first
        pos += count
      end
    end
  end

  def test_short_tail_stays_at_eight_rows_when_narrow
    (1...M::MuseVerifier::TAIL_BATCH).each do |n|
      probe = Probe.new(wide: false)
      probe.prefill((1..n).to_a, tails: true)
      expected = (1..n).each_slice(8).map do |chunk|
        [chunk.size, chunk.size == 1 ? 0 : MODES.fetch(chunk.size), chunk.size]
      end
      assert_equal expected, probe.calls, "n=#{n}"
      assert_equal n, probe.position
    end
  end

  def test_batched_prefill_is_unchanged
    probe = Probe.new(wide: true)
    probe.prefill(Array.new(512 + 12, 1), tails: true)
    assert_equal [[512, 1, 512], [12, MODES.fetch(16), 16]], probe.calls

    probe = Probe.new(wide: true)
    probe.prefill(Array.new(12, 1), tails: false)
    assert_equal [[12, 1, 512]], probe.calls
  end

  def test_batched_tail_takes_the_narrowest_batch
    expected = {
      64 => [[512, 1, 512], [64, 26, 128]],
      128 => [[512, 1, 512], [128, 26, 128]],
      129 => [[512, 1, 512], [129, 27, 256]],
      256 => [[512, 1, 512], [256, 27, 256]],
      257 => [[512, 1, 512], [256, 27, 256], [1, 0, 1]],
      384 => [[512, 1, 512], [256, 27, 256], [128, 26, 128]],
      385 => [[512, 1, 512], [256, 27, 256], [129, 27, 256]],
      511 => [[512, 1, 512], [256, 27, 256], [255, 27, 256]]
    }
    expected.each do |n, calls|
      probe = Probe.new
      probe.prefill(Array.new(512 + n, 1), tails: true)
      assert_equal calls, probe.calls, "n=#{n}"
    end
    probe = Probe.new(batch: 256)
    probe.prefill(Array.new(200, 1), tails: true)
    assert_equal [[200, 1, 256]], probe.calls
    probe = Probe.new(batch: 768)
    probe.prefill(Array.new(768 + 631, 1), tails: true)
    assert_equal [[768, 1, 768], [512, 29, 512], [119, 26, 128]], probe.calls
  end
end
