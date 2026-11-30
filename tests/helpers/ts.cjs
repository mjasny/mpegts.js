const { concatBytes } = require('./bytes.cjs');

const RANDOM_ACCESS_INDICATOR = 0x40;
const DISCONTINUITY_INDICATOR = 0x80;
const PCR_FLAG = 0x10;

// Splits a PSI section or PES packet into the 188-byte TS packets of a PID, counting
// continuity_counter per PID in counters. The first packet has payload_unit_start_indicator
// set, and the adaptation field flags (e.g. DISCONTINUITY_INDICATOR) unless they are 0. The
// last packet is filled up with adaptation field stuffing.
function tsPackets(counters, pid, payload, flags = 0) {
    const packets = [];
    let offset = 0;
    do {
        const first = offset === 0;
        let adaptation = first && flags !== 0 ? 2 : 0;
        if (payload.byteLength - offset < 184 - adaptation) {
            adaptation = 184 - (payload.byteLength - offset);
        }
        counters[pid] = ((counters[pid] ?? 15) + 1) & 0x0f;
        const packet = new Uint8Array(188).fill(0xff);
        packet.set([0x47, (first ? 0x40 : 0) | (pid >> 8), pid & 0xff, (adaptation > 0 ? 0x30 : 0x10) | counters[pid]]);
        if (adaptation > 0) {
            packet[4] = adaptation - 1;
            if (adaptation > 1) {
                packet[5] = first ? flags : 0;
            }
        }
        packet.set(payload.subarray(offset, offset + 184 - adaptation), 4 + adaptation);
        offset += 184 - adaptation;
        packets.push(packet);
    } while (offset < payload.byteLength);
    return packets;
}

// A PSI section after its pointer_field, with a zero CRC_32, which the demuxer does not check
function section(tableId, tableIdExtension, body) {
    const length = 5 + body.length + 4;
    return Uint8Array.from([
        0, tableId, 0xb0 | (length >> 8), length & 0xff,
        tableIdExtension >> 8, tableIdExtension & 0xff, 0xc1, 0, 0, ...body, 0, 0, 0, 0
    ]);
}

const PMT_PID = 0x1000;

// The PAT and PMT of program 1, with the PCR on pcrPid, by default the first of the elementary streams,
// which are [stream_type, elementary_PID] pairs, optionally followed by the bytes of their descriptors
function programTables(counters, streams, pcrPid = streams[0][1]) {
    const pmt = section(0x02, 1, [
        0xe0 | (pcrPid >> 8), pcrPid & 0xff, 0xf0, 0,
        ...streams.flatMap(([type, pid, descriptors = []]) => [
            type, 0xe0 | (pid >> 8), pid & 0xff,
            0xf0 | (descriptors.length >> 8), descriptors.length & 0xff, ...descriptors
        ])
    ]);
    return [
        ...tsPackets(counters, 0, section(0x00, 1, [0, 1, 0xe0 | (PMT_PID >> 8), PMT_PID & 0xff])),
        ...tsPackets(counters, PMT_PID, pmt)
    ];
}

// A PES packet with a PTS (90 kHz). PES_packet_length is 0 (unbounded) unless bounded.
function pes(streamId, pts, payload, bounded = false) {
    const length = bounded ? 8 + payload.byteLength : 0;
    return concatBytes(Uint8Array.from([
        0, 0, 1, streamId, length >> 8, length & 0xff, 0x80, 0x80, 5,
        0x21 | (Math.floor(pts / 2 ** 29) & 0x0e), (pts >> 22) & 0xff, ((pts >> 14) & 0xfe) | 1,
        (pts >> 7) & 0xff, ((pts << 1) & 0xfe) | 1
    ]), payload);
}

// A TS packet with only an adaptation field, which carries a PCR with the base pcrBase (90 kHz)
function pcrPacket(pid, pcrBase) {
    const packet = new Uint8Array(188).fill(0xff);
    packet.set([
        0x47, pid >> 8, pid & 0xff, 0x20, 183, PCR_FLAG,
        Math.floor(pcrBase / 2 ** 25), Math.floor(pcrBase / 2 ** 17) & 0xff, Math.floor(pcrBase / 2 ** 9) & 0xff,
        Math.floor(pcrBase / 2) & 0xff, (pcrBase % 2) * 0x80 | 0x7e, 0
    ]);
    return packet;
}

// The chunk of a byte stream, as TSDemuxer.parseChunks() takes it
function tsChunk(packets) {
    return concatBytes(...packets).buffer;
}

module.exports = {
    RANDOM_ACCESS_INDICATOR, DISCONTINUITY_INDICATOR, tsPackets, programTables, pes, pcrPacket, tsChunk
};
