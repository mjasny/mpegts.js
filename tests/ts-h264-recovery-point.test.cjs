const assert = require('node:assert/strict');
const test = require('node:test');
const loadSource = require('./helpers/load-source.cjs');
const { annexB } = require('./helpers/video.cjs');
const { RANDOM_ACCESS_INDICATOR, tsPackets, programTables, pes, tsChunk } = require('./helpers/ts.cjs');

// Writes H.264 syntax elements (7.2), then rbsp_trailing_bits() and emulation prevention
class BitWriter {
    constructor() {
        this.bits = [];
    }

    u(length, value) {
        for (let i = length - 1; i >= 0; i--) {
            this.bits.push(Math.floor(value / 2 ** i) % 2);
        }
        return this;
    }

    ue(value) {
        const length = Math.floor(Math.log2(value + 1));
        return this.u(length, 0).u(length + 1, value + 1);
    }

    se(value) {
        return this.ue(value > 0 ? 2 * value - 1 : -2 * value);
    }

    nal() {
        const bits = this.bits.concat([1]);
        while (bits.length % 8 !== 0) {
            bits.push(0);
        }
        const bytes = [];
        let zeros = 0;
        for (let i = 0; i < bits.length; i += 8) {
            const byte = bits.slice(i, i + 8).reduce((value, bit) => value * 2 + bit, 0);
            if (zeros >= 2 && byte <= 3) {
                bytes.push(3);
                zeros = 0;
            }
            bytes.push(byte);
            zeros = byte === 0 ? zeros + 1 : 0;
        }
        return Uint8Array.from(bytes);
    }
}

class BitReader {
    constructor(nal) {
        this.bytes = [];
        let zeros = 0;
        for (const byte of nal) {
            if (zeros >= 2 && byte === 3) {
                zeros = 0;
                continue;
            }
            this.bytes.push(byte);
            zeros = byte === 0 ? zeros + 1 : 0;
        }
        this.position = 0;
    }

    u(length) {
        let value = 0;
        for (let i = 0; i < length; i++, this.position++) {
            value = value * 2 + ((this.bytes[this.position >> 3] >> (7 - (this.position & 7))) & 1);
        }
        return value;
    }

    ue() {
        let length = 0;
        while (this.u(1) === 0) {
            length++;
        }
        return 2 ** length - 1 + this.u(length);
    }
}

const SLICE_P = 5;
const SLICE_I = 7;

// Main profile, 16x16 frames, 4-bit frame_num, pic_order_cnt_type 0 with 6-bit
// pic_order_cnt_lsb, no VUI parameters
function sps(levelIdc = 30, maxNumRefFrames = 2) {
    return new BitWriter().u(8, 0x67).u(8, 77).u(8, 0).u(8, levelIdc)
        .ue(0).ue(0).ue(0).ue(2).ue(maxNumRefFrames).u(1, 0).ue(0).ue(0).u(1, 1).u(1, 1).u(1, 0).u(1, 0).nal();
}

// CAVLC, one reference index per list, deblocking_filter_control_present_flag 1
const pps = new BitWriter().u(8, 0x68)
    .ue(0).ue(0).u(1, 0).u(1, 0).ue(0).ue(0).ue(0).u(1, 0).u(2, 0).ue(0).ue(0).ue(0).u(1, 1).u(1, 0).u(1, 0).nal();

// Recovery point SEI message: recovery_frame_cnt 0, exact_match_flag 1, broken_link_flag 0
const recoveryPoint = new BitWriter().u(8, 0x06).u(8, 6).u(8, 1)
    .ue(0).u(1, 1).u(1, 0).u(2, 0).u(1, 1).u(2, 0).nal();

// User data unregistered SEI message, which needs emulation prevention
const userData = () => new BitWriter().u(8, 0x06).u(8, 5).u(8, 17).u(64, 0).u(64, 1).u(8, 0x42);
const userDataAndRecoveryPoint = userData().u(8, 6).u(8, 1)
    .ue(0).u(1, 1).u(1, 0).u(2, 0).u(1, 1).u(2, 0).nal();
const hex = nal => Buffer.from(nal).toString('hex');

const SLICE_DATA = 0xa5;

// A reference slice of the only macroblock. mmco holds difference_of_pic_nums_minus1
// values of memory_management_control_operation 1. padding makes slice_data() longer.
function slice({ idr = false, idrPicId = 0, type, frameNum, pocLsb, mmco = [], padding = 0 }) {
    const writer = new BitWriter().u(8, idr ? 0x65 : 0x61).ue(0).ue(type).ue(0).u(4, frameNum);
    if (idr) {
        writer.ue(idrPicId);
    }
    writer.u(6, pocLsb);
    if (type === SLICE_P) {
        writer.u(1, 0).u(1, 0);
    }
    if (idr) {
        writer.u(1, 0).u(1, 0);
    } else if (mmco.length > 0) {
        writer.u(1, 1);
        for (const difference of mmco) {
            writer.ue(1).ue(difference);
        }
        writer.ue(0);
    } else {
        writer.u(1, 0);
    }
    // slice_qp_delta, disable_deblocking_filter_idc, then a dummy slice_data()
    writer.se(0).ue(1);
    for (let i = 0; i <= padding; i++) {
        writer.u(8, SLICE_DATA);
    }
    return writer.nal();
}

function readSlice(unit) {
    const reader = new BitReader(unit.data.subarray(4));
    const nalType = reader.u(8) & 0x1f;
    reader.ue();
    const type = reader.ue();
    reader.ue();
    const result = { nalType, frameNum: reader.u(4) };
    if (nalType === 5) {
        result.idrPicId = reader.ue();
    }
    result.pocLsb = reader.u(6);
    if (type === SLICE_P) {
        reader.u(2);
    }
    if (nalType === 5) {
        result.marking = [reader.u(1), reader.u(1)];
    } else if (reader.u(1) === 1) {
        result.mmco = [];
        for (let op = reader.ue(); op !== 0; op = reader.ue()) {
            result.mmco.push([op, reader.ue()]);
        }
    }
    reader.ue();
    reader.ue();
    assert.equal(reader.u(8), SLICE_DATA);
    return result;
}

function createDemuxer(events) {
    const load = loadSource();
    const TSDemuxer = load('demux/ts-demuxer.ts').default;
    const demuxer = new TSDemuxer({ ts_packet_size: 188, sync_offset: 0 }, {});
    demuxer.has_video_ = true;
    demuxer.onMediaInfo = () => {};
    demuxer.onTrackMetadata = (type, metadata) => {
        events.push({ init: metadata.codec });
    };
    demuxer.onDataAvailable = (audioTrack, videoTrack) => {
        events.push(...videoTrack.samples.map(describeSample));
        videoTrack.samples = [];
        videoTrack.length = 0;
    };
    return demuxer;
}

function describeSample(sample) {
    assert.equal(sample.length, sample.units.reduce((length, unit) => length + unit.data.byteLength, 0));
    const slices = sample.units.filter(unit => unit.type === 1 || unit.type === 5);
    assert.equal(slices.length, 1);
    assert.equal(slices[0].type, slices[0].data[4] & 0x1f);
    const description = { dts: sample.dts, key: sample.isKeyframe, ...readSlice(slices[0]) };
    const sei = [];
    for (const unit of sample.units) {
        if (unit.type === 6) {
            sei.push(hex(unit.data.subarray(4)));
        }
    }
    if (sei.length > 0) {
        description.sei = sei;
    }
    return description;
}

// Feeds one access unit per PES at 25 fps, in 90 kHz timestamps
function frameFeeder(demuxer) {
    let index = 0;
    return (randomAccess, ...nalus) => {
        const timestamp = 90000 + 3600 * index++;
        demuxer.parseH264Payload(annexB(...nalus), timestamp, timestamp, 0, randomAccess ? 1 : 0);
    };
}

test('TS H.264 random access points without IDR picture become IDR pictures', () => {
    const events = [];
    const demuxer = createDemuxer(events);
    const frame = frameFeeder(demuxer);

    // Joined at a recovery point: the operation unmarks frame_num 3, which precedes it.
    frame(true, sps(), pps, recoveryPoint, slice({ type: SLICE_I, frameNum: 5, pocLsb: 20 }));
    frame(false, slice({ type: SLICE_P, frameNum: 6, pocLsb: 22, mmco: [2] }));
    frame(false, slice({ type: SLICE_P, frameNum: 7, pocLsb: 24, mmco: [0] }));
    // A closed GOP: the next picture follows the recovery point in output order
    frame(true, recoveryPoint, slice({ type: SLICE_I, frameNum: 8, pocLsb: 26 }));
    frame(false, slice({ type: SLICE_P, frameNum: 9, pocLsb: 28 }));
    // Open GOPs: the next picture precedes the recovery point in output order
    frame(true, userDataAndRecoveryPoint, slice({ type: SLICE_I, frameNum: 10, pocLsb: 34 }));
    frame(false, slice({ type: SLICE_P, frameNum: 11, pocLsb: 30 }));
    frame(false, slice({ type: SLICE_P, frameNum: 12, pocLsb: 36 }));
    frame(false, recoveryPoint, slice({ type: SLICE_I, frameNum: 13, pocLsb: 42 }));
    frame(false, slice({ type: SLICE_P, frameNum: 14, pocLsb: 38 }));
    demuxer.dispatchAudioVideoMediaSegment();

    assert.deepEqual(events, [
        { init: 'avc1.4d001e' },
        { dts: 1000, key: true, nalType: 5, frameNum: 0, idrPicId: 7, pocLsb: 0, marking: [0, 0], sei: [hex(recoveryPoint)] },
        { dts: 1040, key: false, nalType: 1, frameNum: 1, pocLsb: 2, mmco: [] },
        { dts: 1080, key: false, nalType: 1, frameNum: 2, pocLsb: 4, mmco: [[1, 0]] },
        { dts: 1120, key: true, nalType: 5, frameNum: 0, idrPicId: 8, pocLsb: 0, marking: [0, 0], sei: [hex(recoveryPoint)] },
        { dts: 1160, key: false, nalType: 1, frameNum: 1, pocLsb: 2 },
        // Decoders must not restart at these, so they lose the keyframe flag
        // and the recovery point SEI message, which Chromium also honors
        { dts: 1200, key: false, nalType: 1, frameNum: 2, pocLsb: 8, sei: [hex(userData().nal())] },
        { dts: 1240, key: false, nalType: 1, frameNum: 3, pocLsb: 4 },
        { dts: 1280, key: false, nalType: 1, frameNum: 4, pocLsb: 10 },
        { dts: 1320, key: false, nalType: 1, frameNum: 5, pocLsb: 16 },
        { dts: 1360, key: false, nalType: 1, frameNum: 6, pocLsb: 12 }
    ]);
});

test('TS H.264 random access point held back is flushed before a codec change', () => {
    const events = [];
    const demuxer = createDemuxer(events);
    const frame = frameFeeder(demuxer);

    frame(true, sps(), pps, recoveryPoint, slice({ type: SLICE_I, frameNum: 5, pocLsb: 20 }));
    frame(false, slice({ type: SLICE_P, frameNum: 6, pocLsb: 22 }));
    frame(true, recoveryPoint, slice({ type: SLICE_I, frameNum: 7, pocLsb: 24 }));
    frame(true, sps(31), pps, recoveryPoint, slice({ type: SLICE_I, frameNum: 2, pocLsb: 10 }));
    frame(false, slice({ type: SLICE_P, frameNum: 3, pocLsb: 12 }));
    demuxer.dispatchAudioVideoMediaSegment();

    assert.deepEqual(events, [
        { init: 'avc1.4d001e' },
        { dts: 1000, key: true, nalType: 5, frameNum: 0, idrPicId: 7, pocLsb: 0, marking: [0, 0], sei: [hex(recoveryPoint)] },
        { dts: 1040, key: false, nalType: 1, frameNum: 1, pocLsb: 2 },
        { dts: 1080, key: false, nalType: 1, frameNum: 2, pocLsb: 4 },
        { init: 'avc1.4d001f' },
        { dts: 1120, key: true, nalType: 5, frameNum: 0, idrPicId: 8, pocLsb: 0, marking: [0, 0], sei: [hex(recoveryPoint)] },
        { dts: 1160, key: false, nalType: 1, frameNum: 1, pocLsb: 2 }
    ]);
});

test('TS H.264 random access points stay unchanged with an invalid SPS', () => {
    const events = [];
    const demuxer = createDemuxer(events);
    const frame = frameFeeder(demuxer);

    // max_num_ref_frames exceeds 16
    frame(true, sps(30, 17), pps, recoveryPoint, slice({ type: SLICE_I, frameNum: 5, pocLsb: 20 }));
    frame(false, slice({ type: SLICE_P, frameNum: 6, pocLsb: 22 }));
    demuxer.dispatchAudioVideoMediaSegment();

    assert.deepEqual(events, [
        { init: 'avc1.4d001e' },
        { dts: 1000, key: true, nalType: 1, frameNum: 5, pocLsb: 20, sei: [hex(recoveryPoint)] },
        { dts: 1040, key: false, nalType: 1, frameNum: 6, pocLsb: 22 }
    ]);
});

test('TS H.264 streams that start with an IDR picture stay unchanged', () => {
    const load = loadSource();
    const TSDemuxer = load('demux/ts-demuxer.ts').default;
    const demuxer = new TSDemuxer({ ts_packet_size: 188, sync_offset: 0 }, {});
    demuxer.has_video_ = true;
    demuxer.onMediaInfo = () => {};
    demuxer.onTrackMetadata = () => {};
    const frame = frameFeeder(demuxer);

    const nalus = [
        [pps, slice({ idr: true, type: SLICE_I, frameNum: 0, pocLsb: 0 })],
        [slice({ type: SLICE_P, frameNum: 1, pocLsb: 2, mmco: [4] })],
        [recoveryPoint, slice({ type: SLICE_I, frameNum: 2, pocLsb: 8 })],
        [slice({ type: SLICE_P, frameNum: 3, pocLsb: 6 })]
    ];
    frame(true, sps(), ...nalus[0]);
    frame(false, ...nalus[1]);
    frame(true, ...nalus[2]);
    frame(false, ...nalus[3]);

    const samples = demuxer.video_track_.samples;
    assert.deepEqual(Array.from(samples, sample => sample.isKeyframe), [true, false, true, false]);
    assert.deepEqual(
        Array.from(samples, sample => Array.from(sample.units, unit => Buffer.from(unit.data.subarray(4)).toString('hex'))),
        nalus.map(units => units.map(unit => Buffer.from(unit).toString('hex')))
    );
});

const VIDEO_PID = 0x100;

// Muxes one access unit per unbounded PES packet at 25 fps, in 90 kHz timestamps
function videoAccessUnits(counters) {
    let index = 0;
    return (flags, ...nalus) => {
        const timestamp = 90000 + 3600 * index++;
        return tsPackets(counters, VIDEO_PID, pes(0xe0, timestamp, annexB(...nalus)), flags);
    };
}

// Long enough for PES packets of three TS packets
const longSlice = options => slice({ padding: 400, ...options });

function demuxTS(counters, accessUnits) {
    const events = [];
    const demuxer = createDemuxer(events);
    demuxer.onError = (type, info) => assert.fail(`${type}: ${info}`);
    demuxer.parseChunks(tsChunk([...programTables(counters, [[0x1b, VIDEO_PID]]), ...accessUnits.flat()]), 0);
    return events;
}

test('TS H.264 pictures after lost TS packets are dropped until decoding can restart', () => {
    const counters = {};
    const accessUnit = videoAccessUnits(counters);
    const accessUnits = [
        accessUnit(RANDOM_ACCESS_INDICATOR, sps(), pps, recoveryPoint, longSlice({ type: SLICE_I, frameNum: 5, pocLsb: 20 })),
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 6, pocLsb: 22 })),
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 7, pocLsb: 24 })),
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 8, pocLsb: 26 })),
        accessUnit(RANDOM_ACCESS_INDICATOR, recoveryPoint, longSlice({ type: SLICE_I, frameNum: 9, pocLsb: 28 })),
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 10, pocLsb: 30 })),
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 11, pocLsb: 32 })),
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 12, pocLsb: 34 })),
        accessUnit(RANDOM_ACCESS_INDICATOR, recoveryPoint, longSlice({ type: SLICE_I, frameNum: 13, pocLsb: 36 })),
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 14, pocLsb: 38 })),
        // Unbounded PES packets end at the next one
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 15, pocLsb: 40 }))
    ];
    // Lost: a TS packet within frame_num 7, then the first one of frame_num 11, which
    // leaves open where frame_num 10 ends
    accessUnits[2].splice(1, 1);
    accessUnits[6].splice(0, 1);

    assert.deepEqual(demuxTS(counters, accessUnits), [
        { init: 'avc1.4d001e' },
        { dts: 1000, key: true, nalType: 5, frameNum: 0, idrPicId: 7, pocLsb: 0, marking: [0, 0], sei: [hex(recoveryPoint)] },
        { dts: 1040, key: false, nalType: 1, frameNum: 1, pocLsb: 2 },
        { dts: 1160, key: true, nalType: 5, frameNum: 0, idrPicId: 8, pocLsb: 0, marking: [0, 0], sei: [hex(recoveryPoint)] },
        // Consecutive IDR pictures differ in idr_pic_id
        { dts: 1320, key: true, nalType: 5, frameNum: 0, idrPicId: 7, pocLsb: 0, marking: [0, 0], sei: [hex(recoveryPoint)] },
        { dts: 1360, key: false, nalType: 1, frameNum: 1, pocLsb: 2 }
    ]);
});

test('TS H.264 random access point held back when TS packets get lost stays unconverted', () => {
    const counters = {};
    const accessUnit = videoAccessUnits(counters);
    const accessUnits = [
        accessUnit(RANDOM_ACCESS_INDICATOR, sps(), pps, recoveryPoint, longSlice({ type: SLICE_I, frameNum: 5, pocLsb: 20 })),
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 6, pocLsb: 22 })),
        // The next picture would tell whether it can become an IDR picture
        accessUnit(RANDOM_ACCESS_INDICATOR, recoveryPoint, longSlice({ type: SLICE_I, frameNum: 7, pocLsb: 24 })),
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 8, pocLsb: 26 })),
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 9, pocLsb: 28 })),
        accessUnit(RANDOM_ACCESS_INDICATOR, recoveryPoint, longSlice({ type: SLICE_I, frameNum: 10, pocLsb: 30 })),
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 11, pocLsb: 32 }))
    ];
    accessUnits[3].splice(1, 1);

    assert.deepEqual(demuxTS(counters, accessUnits), [
        { init: 'avc1.4d001e' },
        { dts: 1000, key: true, nalType: 5, frameNum: 0, idrPicId: 7, pocLsb: 0, marking: [0, 0], sei: [hex(recoveryPoint)] },
        { dts: 1040, key: false, nalType: 1, frameNum: 1, pocLsb: 2 },
        { dts: 1080, key: false, nalType: 1, frameNum: 2, pocLsb: 4 },
        { dts: 1200, key: true, nalType: 5, frameNum: 0, idrPicId: 8, pocLsb: 0, marking: [0, 0], sei: [hex(recoveryPoint)] }
    ]);
});

test('TS H.264 pictures after lost TS packets are dropped for at most 10 seconds, also when more get lost', () => {
    const counters = {};
    const accessUnit = videoAccessUnits(counters);
    // Decoding cannot restart at P pictures
    const accessUnits = [
        accessUnit(RANDOM_ACCESS_INDICATOR, sps(), pps, longSlice({ idr: true, type: SLICE_I, frameNum: 0, pocLsb: 0 }))
    ];
    for (let i = 1; i < 300; i++) {
        accessUnits.push(accessUnit(0, longSlice({ type: SLICE_P, frameNum: i % 16, pocLsb: 2 * i % 64 })));
    }
    // Lost: TS packets at 2000 ms and 7000 ms
    accessUnits[25].splice(1, 1);
    accessUnits[150].splice(1, 1);

    const events = demuxTS(counters, accessUnits);
    assert.deepEqual(events[0], { init: 'avc1.4d001e' });
    // Dropped from 2040 ms on for 10 s; the last PES packet does not end
    const kept = Array.from({ length: 299 }, (_, i) => i).filter(i => i < 25 || i >= 276);
    assert.deepEqual(events.slice(1).map(event => event.dts), kept.map(i => 1000 + 40 * i));
    assert.deepEqual(events[26], { dts: 12040, key: false, nalType: 1, frameNum: 4, pocLsb: 40 });
});

test('TS H.264 IDR pictures made consecutive by lost TS packets differ in idr_pic_id', () => {
    const counters = {};
    const accessUnit = videoAccessUnits(counters);
    const accessUnits = [
        accessUnit(RANDOM_ACCESS_INDICATOR, sps(), pps, longSlice({ idr: true, type: SLICE_I, frameNum: 0, pocLsb: 0 })),
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 1, pocLsb: 2 })),
        accessUnit(RANDOM_ACCESS_INDICATOR, recoveryPoint, longSlice({ type: SLICE_I, frameNum: 2, pocLsb: 4 })),
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 3, pocLsb: 6 })),
        accessUnit(RANDOM_ACCESS_INDICATOR, longSlice({ idr: true, idrPicId: 8, type: SLICE_I, frameNum: 0, pocLsb: 0 })),
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 1, pocLsb: 2 })),
        accessUnit(RANDOM_ACCESS_INDICATOR, recoveryPoint, longSlice({ type: SLICE_I, frameNum: 2, pocLsb: 4 })),
        accessUnit(0, longSlice({ type: SLICE_P, frameNum: 3, pocLsb: 6 }))
    ];
    // Lost: TS packets right after the IDR pictures, which makes the converted
    // random access points follow them
    accessUnits[1].splice(1, 1);
    accessUnits[5].splice(1, 1);

    assert.deepEqual(demuxTS(counters, accessUnits), [
        { init: 'avc1.4d001e' },
        { dts: 1000, key: true, nalType: 5, frameNum: 0, idrPicId: 0, pocLsb: 0, marking: [0, 0] },
        { dts: 1080, key: true, nalType: 5, frameNum: 0, idrPicId: 7, pocLsb: 0, marking: [0, 0], sei: [hex(recoveryPoint)] },
        { dts: 1120, key: false, nalType: 1, frameNum: 1, pocLsb: 2 },
        { dts: 1160, key: true, nalType: 5, frameNum: 0, idrPicId: 8, pocLsb: 0, marking: [0, 0] },
        { dts: 1240, key: true, nalType: 5, frameNum: 0, idrPicId: 7, pocLsb: 0, marking: [0, 0], sei: [hex(recoveryPoint)] }
    ]);
});
