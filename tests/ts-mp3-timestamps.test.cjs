const assert = require('node:assert/strict');
const test = require('node:test');
const loadSource = require('./helpers/load-source.cjs');
const { mp3Frame, concatBytes } = require('./helpers/mp3.cjs');
const { tsPackets, programTables, pes, pcrPacket, tsChunk } = require('./helpers/ts.cjs');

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
    demuxer.onMediaInfo = () => {};
    demuxer.onTrackMetadata = () => {};
    demuxer.onDataAvailable = () => {};
    return demuxer;
}

// [dts in milliseconds, frame index, frame length] of each queued sample
function queuedFrames(demuxer) {
    return Array.from(demuxer.audio_track_.samples, sample => [sample.dts, sample.unit[4], sample.unit.byteLength]);
}

test('TS MPEG audio gives each frame of a PES its own timestamp', () => {
    const demuxer = createDemuxer();
    demuxer.parseMP3Payload(concatBytes(frame(0), frame(1), frame(2)), framePts(0));

    assert.deepEqual(queuedFrames(demuxer), [[1000, 0, 417], [1026, 1, 417], [1052, 2, 417]]);
});

test('TS MPEG audio advances timestamps by the duration of each frame', () => {
    // MPEG-2 Layer III, 64 kbps, 24 kHz: 192-byte frames of 576 samples (24 ms)
    const lsf_frame = mp3Frame([0xff, 0xf3, 0x84, 0x00], 192);
    const demuxer = createDemuxer();
    demuxer.parseMP3Payload(concatBytes(lsf_frame, lsf_frame, lsf_frame), 90000);

    assert.deepEqual(Array.from(demuxer.audio_track_.samples, sample => sample.dts), [1000, 1024, 1048]);
});

for (const split of [200, 2]) {
    test(`TS MPEG audio completes a frame split across two PES ${split} bytes after its start`, () => {
        const demuxer = createDemuxer();
        const split_frame = frame(2);

        demuxer.parseMP3Payload(concatBytes(frame(0), frame(1), split_frame.subarray(0, split)), framePts(0));
        // The PTS of a PES belongs to the first frame starting in it, which is frame 3 here
        demuxer.parseMP3Payload(concatBytes(split_frame.subarray(split), frame(3)), framePts(3));

        assert.deepEqual(queuedFrames(demuxer), [[1000, 0, 417], [1026, 1, 417], [1052, 2, 417], [1078, 3, 417]]);
    });
}

test('TS MPEG audio continues the previous frame for a PES without PTS', () => {
    const demuxer = createDemuxer();
    demuxer.parseMP3Payload(concatBytes(frame(0), frame(1)), framePts(0));
    demuxer.parseMP3Payload(concatBytes(frame(2), frame(3)), undefined);

    assert.deepEqual(queuedFrames(demuxer), [[1000, 0, 417], [1026, 1, 417], [1052, 2, 417], [1078, 3, 417]]);
});

test('TS MPEG audio drops a split frame when the next PES does not continue it', () => {
    const demuxer = createDemuxer();
    const split_frame = frame(2);

    demuxer.parseMP3Payload(concatBytes(frame(0), frame(1), split_frame.subarray(0, 200)), framePts(0));
    // e.g. a splice: the timestamps jump by 10 seconds, the rest of frame 2 is only junk now
    demuxer.parseMP3Payload(concatBytes(split_frame.subarray(200), frame(3)), framePts(3) + 10 * 90000);

    assert.deepEqual(queuedFrames(demuxer), [[1000, 0, 417], [1026, 1, 417], [11078, 3, 417]]);
});

test('TS MPEG audio gives the PES timestamp to the first frame starting in the PES', () => {
    const demuxer = createDemuxer();
    // Joining a stream in the middle: the PES starts with the rest of a frame never seen
    demuxer.parseMP3Payload(concatBytes(frame(0).subarray(100), frame(1), frame(2)), framePts(1));

    assert.deepEqual(queuedFrames(demuxer), [[1026, 1, 417], [1052, 2, 417]]);
});

test('TS MPEG audio drops a PES without PTS if there is no frame before it', () => {
    const demuxer = createDemuxer();
    demuxer.parseMP3Payload(concatBytes(frame(0), frame(1)), undefined);
    demuxer.parseMP3Payload(concatBytes(frame(2), frame(3)), framePts(2));

    assert.deepEqual(queuedFrames(demuxer), [[1052, 2, 417], [1078, 3, 417]]);
});

test('TS MPEG audio drops a PES that lost TS packets, with the split frame before it', () => {
    const demuxer = createDemuxer();
    demuxer.onError = (type, info) => assert.fail(`${type}: ${info}`);
    const counters = {};
    const audio = (n, ...frames) => tsPackets(counters, 0x101, pes(0xc0, framePts(n), concatBytes(...frames), true));
    const split_frames = [frame(2), frame(4)];
    const packets = [
        programTables(counters, [[0x03, 0x101]]),
        audio(0, frame(0), frame(1), split_frames[0].subarray(0, 200)),
        audio(3, split_frames[0].subarray(200), frame(3), split_frames[1].subarray(0, 200)),
        audio(5, split_frames[1].subarray(200), frame(5))
    ];
    packets[2].splice(1, 1);
    demuxer.parseChunks(tsChunk(packets.flat()), 0);

    assert.deepEqual(queuedFrames(demuxer), [[1000, 0, 417], [1026, 1, 417], [1130, 5, 417]]);
});

test('TS MPEG audio fills the gap of a lost PES with silent frames for raw MPEG audio', () => {
    const load = loadSource();
    const TSDemuxer = load('demux/ts-demuxer.ts').default;
    const MP4Remuxer = load('remux/mp4-remuxer.js').default;
    const demuxer = new TSDemuxer({ ts_packet_size: 188, sync_offset: 0 }, {});
    const remuxer = new MP4Remuxer({ isLive: true, fixAudioTimestampGap: true });
    // As in every browser but Firefox: MSE times 'audio/mpeg' by the frame durations alone
    remuxer._mp3UseMpegAudio = true;
    demuxer.onError = (type, info) => assert.fail(`${type}: ${info}`);
    demuxer.onMediaInfo = () => {};
    remuxer.onInitSegment = () => {};
    // The index of each frame, or the header of a silent frame
    const output = [];
    remuxer.onMediaSegment = (type, segment) => {
        const data = new Uint8Array(segment.data);
        for (let offset = 0; offset < data.byteLength; offset += 417) {
            const frame = data.subarray(offset, offset + 417);
            output.push(frame.subarray(4).some(byte => byte !== 0) ? frame[6] : Array.from(frame.subarray(0, 4)));
        }
    };
    remuxer.bindDataSource(demuxer);

    // Layer III frames with CRC, marked after it, two per PES
    const crcFrame = (index) => {
        const data = mp3Frame([0xff, 0xfa, 0x90, 0x00], 417);
        data[6] = index;
        return data;
    };
    const counters = {};
    const audio = (n) => tsPackets(counters, 0x101, pes(0xc0, framePts(n), concatBytes(crcFrame(n), crcFrame(n + 1)), true));
    const packets = [programTables(counters, [[0x03, 0x101]]), audio(1), audio(3), audio(5), audio(7)];
    packets[2].splice(1, 1);
    demuxer.parseChunks(tsChunk(packets.flat()), 0);
    remuxer.flushStashedSamples();

    const silent = [0xff, 0xfb, 0x90, 0x00];
    assert.deepEqual(output, [1, 2, silent, silent, 5, 6, 7, 8]);
});

// The PTS or PCR base (90 kHz) ms after the 33-bit timestamps wrap around, or before it if ms < 0
function wrappedTimestamp(ms) {
    return (2 ** 33 + ms * 90) % 2 ** 33;
}

// The TS packets of the steps ['pcr', ms] and ['audio', ms, frame index], timed by wrappedTimestamp(ms). The PCR
// is on a PID of its own, e.g. the one of video, which audio converted on the fly can arrive a few 100 ms behind.
function wrapAroundPackets(steps) {
    const counters = {};
    return [
        programTables(counters, [[0x03, 0x101]], 0x100),
        ...steps.map(([kind, ms, index]) => kind === 'pcr'
            ? pcrPacket(0x100, wrappedTimestamp(ms))
            : tsPackets(counters, 0x101, pes(0xc0, wrappedTimestamp(ms), frame(index), true)))
    ].flat();
}

test('TS demuxer keeps audio before a PCR wraparound that arrives after it in order', () => {
    const demuxer = createDemuxer();
    demuxer.onError = (type, info) => assert.fail(`${type}: ${info}`);
    demuxer.parseChunks(tsChunk(wrapAroundPackets([
        ['pcr', -100], ['audio', -400, 0], ['pcr', 200], ['audio', -100, 1], ['audio', 200, 2]
    ])), 0);

    // The wraparound in milliseconds, which the demuxer rounds timestamps down to
    const wraparound = Math.floor(2 ** 33 / 90);
    assert.deepEqual(
        queuedFrames(demuxer).map(([dts, index]) => [dts - wraparound, index]),
        [[-400, 0], [-100, 1], [200, 2]]
    );
});

test('TS demuxer keeps audio before a PCR wraparound in order when the stream starts after it', () => {
    const demuxer = createDemuxer();
    demuxer.onError = (type, info) => assert.fail(`${type}: ${info}`);
    demuxer.parseChunks(tsChunk(wrapAroundPackets([['pcr', 200], ['audio', -100, 0], ['audio', 200, 1]])), 0);

    assert.deepEqual(queuedFrames(demuxer).map(([dts, index]) => [dts, index]), [[-100, 0], [200, 1]]);
});
