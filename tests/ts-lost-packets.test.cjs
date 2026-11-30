const assert = require('node:assert/strict');
const test = require('node:test');
const loadSource = require('./helpers/load-source.cjs');
const { mp3Frame, concatBytes } = require('./helpers/mp3.cjs');
const { DISCONTINUITY_INDICATOR, tsPackets, programTables, pes, tsChunk } = require('./helpers/ts.cjs');

// MPEG-1 Layer III, 128 kbps, 44.1 kHz: 417-byte frames of 1152 samples (26.12 ms).
// The byte after the header marks each frame, so tests can tell frames apart.
function frame(index) {
    const data = mp3Frame([0xff, 0xfb, 0x90, 0x00], 417);
    data[4] = index;
    return data;
}

// PES timestamp (90 kHz) of the n-th frame of the stream, which starts at 1 second
function framePts(n) {
    return 90000 + Math.round(n * 1152 * 90000 / 44100);
}

function createDemuxer() {
    const TSDemuxer = loadSource()('demux/ts-demuxer.ts').default;
    const demuxer = new TSDemuxer({ ts_packet_size: 188, sync_offset: 0 }, {});
    demuxer.has_audio_ = true;
    demuxer.onError = (type, info) => assert.fail(`${type}: ${info}`);
    demuxer.onMediaInfo = () => {};
    demuxer.onTrackMetadata = () => {};
    demuxer.onDataAvailable = () => {};
    return demuxer;
}

// [dts in milliseconds, frame index, frame length] of each queued sample, after checking its data
function queuedFrames(demuxer) {
    return Array.from(demuxer.audio_track_.samples, sample => {
        assert.deepEqual(Uint8Array.from(sample.unit), frame(sample.unit[4]));
        return [sample.dts, sample.unit[4], sample.unit.byteLength];
    });
}

// The TS packets of the n-th and the next frame, in a PES packet with PES_packet_length unless
// bounded is false. The first of the five TS packets has the adaptation field flags unless they are 0.
function audioPackets(counters, n, flags = 0, bounded = true) {
    return tsPackets(counters, 0x101, pes(0xc0, framePts(n), concatBytes(frame(n), frame(n + 1)), bounded), flags);
}

test('TS duplicate packets and discontinuity_indicator lose no data, transport errors do', () => {
    const demuxer = createDemuxer();
    const counters = {};
    // Without PES_packet_length, the PES packets of frames 2 to 5 end only where the next one starts
    const packets = [
        programTables(counters, [[0x03, 0x101]]), audioPackets(counters, 0), audioPackets(counters, 2, 0, false)
    ];
    counters[0x101] += 5;
    packets.push(
        audioPackets(counters, 4, DISCONTINUITY_INDICATOR, false), audioPackets(counters, 6), audioPackets(counters, 8)
    );
    // Duplicates, also of the packet with discontinuity_indicator
    packets[2].splice(2, 0, packets[2][1].slice());
    packets[3].splice(1, 0, packets[3][0].slice());
    // transport_error_indicator
    packets[4][1][1] |= 0x80;
    demuxer.parseChunks(tsChunk(packets.flat()), 0);

    assert.deepEqual(queuedFrames(demuxer), [
        [1000, 0, 417], [1026, 1, 417], [1052, 2, 417], [1078, 3, 417],
        [1104, 4, 417], [1130, 5, 417], [1208, 8, 417], [1235, 9, 417]
    ]);
});

test('TS packets with an adaptation field beyond their end are dropped as damaged', () => {
    const demuxer = createDemuxer();
    const counters = {};
    const packets = [
        programTables(counters, [[0x03, 0x101]]),
        audioPackets(counters, 0), audioPackets(counters, 2), audioPackets(counters, 4)
    ];
    // adaptation_field_control 3, adaptation_field_length 184
    packets[2][1][3] |= 0x20;
    packets[2][1][4] = 184;
    demuxer.parseChunks(tsChunk(packets.flat()), 0);

    assert.deepEqual(queuedFrames(demuxer), [[1000, 0, 417], [1026, 1, 417], [1104, 4, 417], [1130, 5, 417]]);
});

test('TS demuxer finds the next packet after lost bytes, and drops the PES packets they damaged', () => {
    const demuxer = createDemuxer();
    const counters = {};
    const frames = (first, count) => concatBytes(...Array.from({ length: count }, (_, i) => frame(first + i)));
    const stream = new Uint8Array(tsChunk([
        programTables(counters, [[0x03, 0x101]]),
        // 23 packets, without PES_packet_length
        tsPackets(counters, 0x101, pes(0xc0, framePts(0), frames(0, 10))),
        tsPackets(counters, 0x101, pes(0xc0, framePts(10), frames(10, 2), true))
    ].flat()));
    // From the 4th packet of the first PES to the 20th, after its first frame: as 16 packets
    // are missing, the continuity_counter of the packet found next continues the one cut short
    const loss_start = 5 * 188 + 100;
    const damaged = concatBytes(stream.subarray(0, loss_start), stream.subarray(loss_start + 16 * 188 - 50));
    // The first chunk ends before the sync byte after the next packet start
    const consumed = demuxer.parseChunks(damaged.slice(0, 1340).buffer, 0);
    demuxer.parseChunks(damaged.slice(consumed).buffer, consumed);

    assert.deepEqual(queuedFrames(demuxer), [[1261, 10, 417], [1287, 11, 417]]);
});
