// Starts H.264 decoding at non-IDR random access points.
//
// Broadcast and IPTV streams often contain no IDR pictures at all: random
// access is offered by I pictures with a recovery point SEI message and/or the
// MPEG-TS random_access_indicator. The slice headers after such a picture still
// describe the encoder's decoded picture buffer, which includes pictures from
// before the join point: memory management control operations remove pictures
// the decoder never received, and reference picture lists can name pictures
// that do not exist. Lenient decoders conceal this, strict ones (for example
// FFmpeg with AV_EF_EXPLODE, as used by Chromium) reject the stream.
//
// H264RecoveryPointRewriter fixes the stream without touching coded picture
// data. The first random access picture becomes an IDR picture, frame_num and
// pic_order_cnt_lsb of the following slices are rebased onto it, memory
// management control operations that refer to pictures from before the join
// point are removed, and reference picture lists with missing entries are
// rewritten to use an available picture instead. Non-reference pictures that
// precede the random access picture in output order and need missing
// references are dropped.
//
// Decoders restart at keyframes after seeks or track changes. Later random
// access points therefore become IDR pictures as well when that is lossless:
// their recovery point SEI message promises an exact match from that picture
// on, and the next picture does not precede it in output order (a leading
// picture of an open GOP, which can need pictures from before the random
// access point). Such access units are held back until the next picture
// arrives. Keyframes and pictures with a recovery point SEI message (which
// Chromium treats as keyframes) that are not converted lose that status when a
// converted one precedes them by at most KEYFRAME_DEMOTION_WINDOW, so that
// decoders restart there instead. Rewriting continues until the next IDR
// picture or memory_management_control_operation 5; after that the stream is
// passed through unchanged.
//
// When data is lost, e.g. MPEG-TS packets of a live stream received over UDP,
// the pictures after the gap can refer to pictures that are gone. After
// discontinuity(), access units are therefore dropped until decoding can
// restart as at the start: at an IDR picture or a random access point that
// becomes one.

export interface H264RecoveryPointUnit {
    type: number;
    // 4-byte big-endian length followed by the NAL unit (H264NaluAVC1 layout)
    data: Uint8Array;
}

export interface H264RecoveryPointAccessUnit {
    units: H264RecoveryPointUnit[];
    isKeyframe: boolean;
    dts: number;    // milliseconds
}

export interface H264RecoveryPointLogger {
    warn(message: string): void;
    verbose(message: string): void;
}

const STATE_WAITING = 0;
const STATE_REWRITING = 1;
const STATE_PASSTHROUGH = 2;

const START_CONVERTED = 0;
const START_WAIT = 1;
const START_GIVE_UP = 2;

const DECISION_NONE = 0;
const DECISION_PENDING = 1;
const DECISION_CONVERT = 2;
const DECISION_KEEP = 3;

const MAX_HELD_ACCESS_UNITS = 8;
// Milliseconds
const KEYFRAME_DEMOTION_WINDOW = 10000;
// Milliseconds after lost data, after which access units are passed on again,
// even if decoding cannot restart at an IDR picture
const RESTART_TIMEOUT = 10000;
// idr_pic_id values of converted IDR pictures. They take 7 bits, so the slice
// header of a random access point with sliding window marking grows by exactly
// one byte, which keeps the alignment of I_PCM macroblocks in CAVLC slices.
const IDR_PIC_ID_A = 7;
const IDR_PIC_ID_B = 8;

const NAL_SLICE = 1;
const NAL_SLICE_DPA = 2;
const NAL_SLICE_IDR = 5;
const NAL_SEI = 6;
const NAL_SPS = 7;
const NAL_PPS = 8;
const NAL_AUD = 9;
const NAL_END_OF_SEQUENCE = 10;
const NAL_END_OF_STREAM = 11;

const SEI_RECOVERY_POINT = 6;

const SLICE_P = 0;
const SLICE_B = 1;
const SLICE_I = 2;
const SLICE_SP = 3;
const SLICE_SI = 4;

const MARK_UNUSED = 0;
const MARK_SHORT = 1;
const MARK_LONG = 2;

const PARITY_TOP = 0;
const PARITY_BOTTOM = 1;
const PARITY_FRAME = 2;

const MAX_MESSAGES = 20;

interface SequenceParameters {
    log2_max_frame_num: number;
    poc_type: number;
    log2_max_poc_lsb: number;
    delta_pic_order_always_zero: number;
    max_num_ref_frames: number;
    frame_mbs_only: number;
    separate_colour_plane: number;
    chroma_array_type: number;
    pic_size_in_map_units: number;
}

interface PictureParameters {
    sps_id: number;
    entropy_coding_mode: number;
    bottom_field_pic_order_in_frame_present: number;
    num_slice_groups_minus1: number;
    slice_group_map_type: number;
    slice_group_change_rate: number;
    num_ref_idx_active: number[];
    weighted_pred: number;
    weighted_bipred_idc: number;
    deblocking_filter_control_present: number;
    redundant_pic_cnt_present: number;
}

interface RecoveryPoint {
    recovery_frame_cnt: number;
    exact_match: boolean;
}

interface SeiMessage {
    type: number;
    // Offsets into the RBSP of the SEI NAL unit
    start: number;
    payload: number;
    end: number;
}

interface ConversionProblem {
    reason: string;
    // Whether the problem rules out rewriting the stream at all, rather than
    // just converting this picture.
    fatal: boolean;
}

interface ListModification {
    idc: number;
    value: number;
}

interface MarkingOperation {
    op: number;
    pic_num_diff: number;   // difference_of_pic_nums_minus1 + 1
    long_term_pic_num: number;
    long_term_frame_idx: number;
    max_long_term_frame_idx_plus1: number;
}

interface Slice {
    nal_ref_idc: number;
    nal_type: number;
    slice_type: number;
    pps_id: number;
    sps: SequenceParameters;
    pps: PictureParameters;
    frame_num: number;
    field_pic: number;
    bottom_field: number;
    idr_pic_id: number;
    poc_lsb: number;
    delta_poc_bottom: number;
    delta_poc0: number;
    delta_poc1: number;
    redundant_pic_cnt: number;
    num_ref_idx_active: number[];
    modifications: (ListModification[] | null)[];
    adaptive: number;
    operations: MarkingOperation[];
    // Bit positions in rbsp; the NAL unit header byte is at position 0.
    frame_num_pos: number;
    field_end_pos: number;
    poc_pos: number;
    modification_pos: number;
    weight_table_pos: number;
    marking_pos: number;
    marking_end_pos: number;
    header_end_pos: number;
    rbsp: Uint8Array;
}

interface FrameStore {
    frame_num: number;
    marking: number[];      // per field: top, bottom
    poc: number[];          // per field: top, bottom
    long_term_frame_idx: number;
    non_existing: boolean;
}

interface Dpb {
    stores: FrameStore[];
    max_long_term_frame_idx: number;    // -1: no long-term frame indices
}

interface PictureContext {
    parity: number;
    frame_num: number;
    max_frame_num: number;
    current: FrameStore;
}

interface RefPic {
    store: FrameStore | null;       // null: the picture is not available
    parity: number;
    long_term: boolean;
    pic_num: number;                // PicNum or LongTermPicNum
}

interface MarkingResult {
    operations: MarkingOperation[];
    changed: boolean;
    long_term_current: boolean;
}

interface Picture {
    first: Slice;
    parity: number;
    reference: boolean;
    idr: boolean;
    frame_num: number;
    poc_msb: number;
    poc_lsb: number;
    field_poc: number[];
    poc: number;
    store: FrameStore;
    second_field: boolean;
    operations: MarkingOperation[] | null;
    operations_changed: boolean;
    mmco5: boolean;
    drop: boolean;
    units: H264RecoveryPointUnit[];
}

// A random access point held back until the next picture.
interface Hold {
    rap: Slice;             // its first slice
    index: number;          // the index of that slice in the access unit
    current: Slice;         // first slice of the picture scanned last
    second: boolean;        // whether its second field has been seen
    lowest_poc: number;     // lowest POC of its fields, relative to rap
    boundary: boolean;      // an access unit delimiter follows current
}

class RbspReader {

    public pos: number;

    private readonly data_: Uint8Array;
    private readonly end_: number;

    public constructor(data: Uint8Array, pos: number) {
        this.data_ = data;
        this.end_ = data.length * 8;
        this.pos = pos;
    }

    public bit(): number {
        if (this.pos >= this.end_) {
            throw new Error('bitstream overrun');
        }
        const value = (this.data_[this.pos >>> 3] >>> (7 - (this.pos & 7))) & 1;
        this.pos++;
        return value;
    }

    public bits(count: number): number {
        let value = 0;
        for (let i = 0; i < count; i++) {
            value = value * 2 + this.bit();
        }
        return value;
    }

    public ue(): number {
        let zeros = 0;
        while (this.bit() === 0) {
            if (++zeros > 31) {
                throw new Error('invalid Exp-Golomb code');
            }
        }
        return zeros === 0 ? 0 : Math.pow(2, zeros) - 1 + this.bits(zeros);
    }

    public se(): number {
        const value = this.ue();
        return value % 2 === 1 ? (value + 1) / 2 : -(value / 2);
    }

}

class RbspWriter {

    private buffer_: Uint8Array;
    private length_: number = 0;
    private current_: number = 0;
    private count_: number = 0;

    public constructor(capacity: number) {
        this.buffer_ = new Uint8Array(Math.max(capacity, 64));
    }

    public bit(value: number): void {
        this.current_ = (this.current_ << 1) | (value & 1);
        if (++this.count_ === 8) {
            this.push(this.current_);
            this.current_ = 0;
            this.count_ = 0;
        }
    }

    public bits(value: number, count: number): void {
        for (let i = count - 1; i >= 0; i--) {
            this.bit(Math.floor(value / Math.pow(2, i)) % 2);
        }
    }

    public ue(value: number): void {
        const code = value + 1;
        let length = 0;
        while (Math.pow(2, length + 1) <= code) {
            length++;
        }
        for (let i = 0; i < length; i++) {
            this.bit(0);
        }
        this.bits(code, length + 1);
    }

    public aligned(): boolean {
        return this.count_ === 0;
    }

    public copyBits(source: Uint8Array, from: number, to: number): void {
        let pos = from;
        while (pos < to && this.count_ !== 0) {
            this.bit(source[pos >>> 3] >>> (7 - (pos & 7)));
            pos++;
        }
        const shift = pos & 7;
        if (shift === 0 && to - pos >= 8) {
            const bytes = (to - pos) >>> 3;
            this.copyBytes(source, pos >>> 3, (pos >>> 3) + bytes);
            pos += bytes * 8;
        }
        while (to - pos >= 8) {
            const i = pos >>> 3;
            this.push(((source[i] << shift) | (source[i + 1] >>> (8 - shift))) & 0xFF);
            pos += 8;
        }
        while (pos < to) {
            this.bit(source[pos >>> 3] >>> (7 - (pos & 7)));
            pos++;
        }
    }

    // Requires a byte-aligned writer.
    public copyBytes(source: Uint8Array, from: number, to: number): void {
        if (to <= from) {
            return;
        }
        this.reserve(to - from);
        this.buffer_.set(source.subarray(from, to), this.length_);
        this.length_ += to - from;
    }

    public finish(): Uint8Array {
        if (this.count_ !== 0) {
            this.push((this.current_ << (8 - this.count_)) & 0xFF);
            this.current_ = 0;
            this.count_ = 0;
        }
        return this.buffer_.subarray(0, this.length_);
    }

    private push(byte: number): void {
        this.reserve(1);
        this.buffer_[this.length_++] = byte;
    }

    private reserve(bytes: number): void {
        if (this.length_ + bytes <= this.buffer_.length) {
            return;
        }
        const grown = new Uint8Array(Math.max(this.buffer_.length * 2, this.length_ + bytes));
        grown.set(this.buffer_.subarray(0, this.length_));
        this.buffer_ = grown;
    }

}

function mod(value: number, modulus: number): number {
    const remainder = value % modulus;
    return remainder < 0 ? remainder + modulus : remainder;
}

function ceilLog2(value: number): number {
    let bits = 0;
    while (Math.pow(2, bits) < value) {
        bits++;
    }
    return bits;
}

function isSliceNal(type: number): boolean {
    return type === NAL_SLICE || type === NAL_SLICE_DPA || type === NAL_SLICE_IDR;
}

function isIntraSlice(slice_type: number): boolean {
    return slice_type === SLICE_I || slice_type === SLICE_SI;
}

// Removes emulation prevention bytes. The input starts at `start`; trailing
// zero bytes belong to the byte stream, not to the NAL unit, and are dropped.
function unescapeNal(data: Uint8Array, start: number): Uint8Array {
    let end = data.length;
    while (end > start && data[end - 1] === 0) {
        end--;
    }
    const output = new Uint8Array(Math.max(end - start, 0));
    let length = 0;
    let zeros = 0;
    for (let i = start; i < end; i++) {
        const byte = data[i];
        if (zeros >= 2 && byte === 3) {
            zeros = 0;
            continue;
        }
        output[length++] = byte;
        zeros = byte === 0 ? zeros + 1 : 0;
    }
    return output.subarray(0, length);
}

// Adds emulation prevention bytes and the 4-byte length prefix.
function escapeNal(rbsp: Uint8Array): Uint8Array {
    let extra = 0;
    let zeros = 0;
    for (let i = 0; i < rbsp.length; i++) {
        const byte = rbsp[i];
        if (zeros >= 2 && byte <= 3) {
            extra++;
            zeros = 0;
        }
        zeros = byte === 0 ? zeros + 1 : 0;
    }
    const trailing = rbsp.length > 0 && rbsp[rbsp.length - 1] === 0 ? 1 : 0;
    const size = rbsp.length + extra + trailing;
    const output = new Uint8Array(4 + size);
    output[0] = (size >>> 24) & 0xFF;
    output[1] = (size >>> 16) & 0xFF;
    output[2] = (size >>> 8) & 0xFF;
    output[3] = size & 0xFF;
    let pos = 4;
    zeros = 0;
    for (let i = 0; i < rbsp.length; i++) {
        const byte = rbsp[i];
        if (zeros >= 2 && byte <= 3) {
            output[pos++] = 3;
            zeros = 0;
        }
        output[pos++] = byte;
        zeros = byte === 0 ? zeros + 1 : 0;
    }
    if (trailing) {
        output[pos] = 3;
    }
    return output;
}

function writeBitsAt(data: Uint8Array, pos: number, value: number, count: number): void {
    for (let i = 0; i < count; i++) {
        const bit = Math.floor(value / Math.pow(2, count - 1 - i)) % 2;
        const index = (pos + i) >>> 3;
        const mask = 0x80 >>> ((pos + i) & 7);
        data[index] = bit ? data[index] | mask : data[index] & ~mask;
    }
}

function stopBitPosition(rbsp: Uint8Array): number {
    let last = rbsp.length - 1;
    while (last >= 0 && rbsp[last] === 0) {
        last--;
    }
    if (last < 0) {
        return 0;
    }
    let trailing_zeros = 0;
    while (((rbsp[last] >>> trailing_zeros) & 1) === 0) {
        trailing_zeros++;
    }
    return last * 8 + 7 - trailing_zeros;
}

function skipScalingList(reader: RbspReader, size: number): void {
    let last = 8;
    let next = 8;
    for (let i = 0; i < size; i++) {
        if (next !== 0) {
            next = (last + reader.se() + 256) % 256;
        }
        last = next === 0 ? last : next;
    }
}

function parseSps(rbsp: Uint8Array): { id: number, sps: SequenceParameters } {
    const reader = new RbspReader(rbsp, 8);
    const profile_idc = reader.bits(8);
    reader.bits(16);
    const id = reader.ue();
    if (id > 31) {
        throw new Error('invalid seq_parameter_set_id');
    }
    let chroma_format_idc = 1;
    let separate_colour_plane = 0;
    if (profile_idc === 100 || profile_idc === 110 || profile_idc === 122 || profile_idc === 244 ||
            profile_idc === 44 || profile_idc === 83 || profile_idc === 86 || profile_idc === 118 ||
            profile_idc === 128 || profile_idc === 138 || profile_idc === 139 || profile_idc === 134 ||
            profile_idc === 135) {
        chroma_format_idc = reader.ue();
        if (chroma_format_idc === 3) {
            separate_colour_plane = reader.bit();
        }
        reader.ue();    // bit_depth_luma_minus8
        reader.ue();    // bit_depth_chroma_minus8
        reader.bit();   // qpprime_y_zero_transform_bypass_flag
        if (reader.bit()) {
            const lists = chroma_format_idc !== 3 ? 8 : 12;
            for (let i = 0; i < lists; i++) {
                if (reader.bit()) {
                    skipScalingList(reader, i < 6 ? 16 : 64);
                }
            }
        }
    }
    const log2_max_frame_num = reader.ue() + 4;
    const poc_type = reader.ue();
    let log2_max_poc_lsb = 0;
    let delta_pic_order_always_zero = 0;
    if (poc_type === 0) {
        log2_max_poc_lsb = reader.ue() + 4;
    } else if (poc_type === 1) {
        delta_pic_order_always_zero = reader.bit();
        reader.se();    // offset_for_non_ref_pic
        reader.se();    // offset_for_top_to_bottom_field
        const cycle = reader.ue();
        if (cycle > 255) {
            throw new Error('invalid num_ref_frames_in_pic_order_cnt_cycle');
        }
        for (let i = 0; i < cycle; i++) {
            reader.se();
        }
    } else if (poc_type !== 2) {
        throw new Error('invalid pic_order_cnt_type');
    }
    if (log2_max_frame_num > 16 || log2_max_poc_lsb > 16) {
        throw new Error('invalid frame_num or pic_order_cnt_lsb size');
    }
    const max_num_ref_frames = reader.ue();
    if (max_num_ref_frames > 16) {
        throw new Error('invalid max_num_ref_frames');
    }
    reader.bit();   // gaps_in_frame_num_value_allowed_flag
    const width_in_mbs = reader.ue() + 1;
    const height_in_map_units = reader.ue() + 1;
    const frame_mbs_only = reader.bit();
    return {
        id: id,
        sps: {
            log2_max_frame_num: log2_max_frame_num,
            poc_type: poc_type,
            log2_max_poc_lsb: log2_max_poc_lsb,
            delta_pic_order_always_zero: delta_pic_order_always_zero,
            max_num_ref_frames: max_num_ref_frames,
            frame_mbs_only: frame_mbs_only,
            separate_colour_plane: separate_colour_plane,
            chroma_array_type: separate_colour_plane ? 0 : chroma_format_idc,
            pic_size_in_map_units: width_in_mbs * height_in_map_units,
        },
    };
}

// Only the fields up to redundant_pic_cnt_present_flag are needed, which keeps
// the PPS independent of its SPS.
function parsePps(rbsp: Uint8Array): { id: number, pps: PictureParameters } {
    const reader = new RbspReader(rbsp, 8);
    const id = reader.ue();
    const sps_id = reader.ue();
    if (id > 255 || sps_id > 31) {
        throw new Error('invalid parameter set id');
    }
    const entropy_coding_mode = reader.bit();
    const bottom_field_pic_order_in_frame_present = reader.bit();
    const num_slice_groups_minus1 = reader.ue();
    let slice_group_map_type = 0;
    let slice_group_change_rate = 1;
    if (num_slice_groups_minus1 > 7) {
        throw new Error('invalid num_slice_groups_minus1');
    }
    if (num_slice_groups_minus1 > 0) {
        slice_group_map_type = reader.ue();
        if (slice_group_map_type === 0) {
            for (let i = 0; i <= num_slice_groups_minus1; i++) {
                reader.ue();
            }
        } else if (slice_group_map_type === 2) {
            for (let i = 0; i < num_slice_groups_minus1; i++) {
                reader.ue();
                reader.ue();
            }
        } else if (slice_group_map_type >= 3 && slice_group_map_type <= 5) {
            reader.bit();
            slice_group_change_rate = reader.ue() + 1;
        } else if (slice_group_map_type === 6) {
            const pic_size_in_map_units = reader.ue() + 1;
            const bits = ceilLog2(num_slice_groups_minus1 + 1);
            for (let i = 0; i < pic_size_in_map_units; i++) {
                reader.bits(bits);
            }
        }
    }
    const num_ref_idx_active = [reader.ue() + 1, reader.ue() + 1];
    const weighted_pred = reader.bit();
    const weighted_bipred_idc = reader.bits(2);
    reader.se();    // pic_init_qp_minus26
    reader.se();    // pic_init_qs_minus26
    reader.se();    // chroma_qp_index_offset
    const deblocking_filter_control_present = reader.bit();
    reader.bit();   // constrained_intra_pred_flag
    const redundant_pic_cnt_present = reader.bit();
    return {
        id: id,
        pps: {
            sps_id: sps_id,
            entropy_coding_mode: entropy_coding_mode,
            bottom_field_pic_order_in_frame_present: bottom_field_pic_order_in_frame_present,
            num_slice_groups_minus1: num_slice_groups_minus1,
            slice_group_map_type: slice_group_map_type,
            slice_group_change_rate: slice_group_change_rate,
            num_ref_idx_active: num_ref_idx_active,
            weighted_pred: weighted_pred,
            weighted_bipred_idc: weighted_bipred_idc,
            deblocking_filter_control_present: deblocking_filter_control_present,
            redundant_pic_cnt_present: redundant_pic_cnt_present,
        },
    };
}

// Splits the RBSP of an SEI NAL unit into its messages. Parsing stops at
// truncated message headers; the payload of the last message can extend past
// the end of the data.
function seiMessages(rbsp: Uint8Array): SeiMessage[] {
    const messages: SeiMessage[] = [];
    let pos = 1;
    while (pos < rbsp.length && !(pos === rbsp.length - 1 && rbsp[pos] === 0x80)) {
        const start = pos;
        let type = 0;
        while (pos < rbsp.length && rbsp[pos] === 0xFF) {
            type += 255;
            pos++;
        }
        if (pos >= rbsp.length) {
            break;
        }
        type += rbsp[pos++];
        let size = 0;
        while (pos < rbsp.length && rbsp[pos] === 0xFF) {
            size += 255;
            pos++;
        }
        if (pos >= rbsp.length) {
            break;
        }
        size += rbsp[pos++];
        messages.push({ type: type, start: start, payload: pos, end: pos + size });
        pos += size;
    }
    return messages;
}

function findRecoveryPoint(unit: H264RecoveryPointUnit): RecoveryPoint | null {
    const rbsp = unescapeNal(unit.data, 4);
    const messages = seiMessages(rbsp);
    for (let i = 0; i < messages.length; i++) {
        if (messages[i].type === SEI_RECOVERY_POINT) {
            try {
                const reader = new RbspReader(rbsp.subarray(messages[i].payload, Math.min(messages[i].end, rbsp.length)), 0);
                const recovery_frame_cnt = reader.ue();
                return { recovery_frame_cnt: recovery_frame_cnt, exact_match: reader.bit() === 1 };
            } catch (error) {
                return { recovery_frame_cnt: -1, exact_match: false };
            }
        }
    }
    return null;
}

// Removes recovery point SEI messages from the access unit, and SEI NAL units
// that are left empty. SEI NAL units that cannot be parsed are kept as they
// are. Returns whether anything was removed.
function removeRecoveryPoints(units: H264RecoveryPointUnit[]): boolean {
    let removed = false;
    let length = 0;
    for (let i = 0; i < units.length; i++) {
        const unit = units[i];
        if (unit.type === NAL_SEI) {
            const rbsp = unescapeNal(unit.data, 4);
            const messages = seiMessages(rbsp);
            if (messages.length > 0 && messages[messages.length - 1].end === rbsp.length - 1 &&
                    rbsp[rbsp.length - 1] === 0x80) {
                const output = new Uint8Array(rbsp.length);
                output[0] = rbsp[0];
                let size = 1;
                for (let j = 0; j < messages.length; j++) {
                    if (messages[j].type !== SEI_RECOVERY_POINT) {
                        output.set(rbsp.subarray(messages[j].start, messages[j].end), size);
                        size += messages[j].end - messages[j].start;
                    }
                }
                if (size < rbsp.length - 1) {
                    removed = true;
                    if (size === 1) {
                        continue;
                    }
                    output[size++] = 0x80;
                    unit.data = escapeNal(output.subarray(0, size));
                }
            }
        }
        units[length++] = unit;
    }
    units.length = length;
    return removed;
}

function conversionProblem(slice: Slice): ConversionProblem | null {
    if (slice.nal_type !== NAL_SLICE) {
        return { reason: `NAL unit type ${slice.nal_type}`, fatal: true };
    }
    if (slice.sps.poc_type === 1) {
        return { reason: 'pic_order_cnt_type 1', fatal: true };
    }
    if (!isIntraSlice(slice.slice_type)) {
        return { reason: 'not an intra picture', fatal: false };
    }
    if (slice.nal_ref_idc === 0) {
        return { reason: 'non-reference picture', fatal: false };
    }
    for (let i = 0; i < slice.operations.length; i++) {
        if (slice.operations[i].op === 4 || slice.operations[i].op === 6) {
            return { reason: 'long-term reference marking', fatal: false };
        }
    }
    return null;
}

// Detection of the first VCL NAL unit of a primary coded picture (7.4.1.2.4).
function startsNewPicture(previous: Slice, slice: Slice): boolean {
    if (slice.frame_num !== previous.frame_num || slice.pps_id !== previous.pps_id ||
            slice.field_pic !== previous.field_pic || slice.bottom_field !== previous.bottom_field ||
            (slice.nal_ref_idc === 0) !== (previous.nal_ref_idc === 0)) {
        return true;
    }
    if (slice.sps.poc_type === 0 && previous.sps.poc_type === 0 &&
            (slice.poc_lsb !== previous.poc_lsb || slice.delta_poc_bottom !== previous.delta_poc_bottom)) {
        return true;
    }
    if (slice.sps.poc_type === 1 && previous.sps.poc_type === 1 &&
            (slice.delta_poc0 !== previous.delta_poc0 || slice.delta_poc1 !== previous.delta_poc1)) {
        return true;
    }
    const idr = slice.nal_type === NAL_SLICE_IDR;
    if (idr !== (previous.nal_type === NAL_SLICE_IDR)) {
        return true;
    }
    return idr && slice.idr_pic_id !== previous.idr_pic_id;
}

function sliceParity(slice: Slice): number {
    return slice.field_pic ? (slice.bottom_field ? PARITY_BOTTOM : PARITY_TOP) : PARITY_FRAME;
}

// Whether the slice starts the second field of the field pair that picture
// started (compared on the original, not rebased frame_num).
function isSecondFieldOf(picture: Picture, slice: Slice): boolean {
    const parity = sliceParity(slice);
    return parity !== PARITY_FRAME && picture.parity !== PARITY_FRAME && picture.parity !== parity &&
        !picture.second_field && picture.first.frame_num === slice.frame_num &&
        picture.reference === (slice.nal_ref_idc !== 0);
}

// Whether slice starts the second field of the field that first starts.
function isSecondFieldSlice(first: Slice, slice: Slice): boolean {
    return first.field_pic === 1 && slice.field_pic === 1 && first.bottom_field !== slice.bottom_field &&
        first.frame_num === slice.frame_num && (first.nal_ref_idc === 0) === (slice.nal_ref_idc === 0);
}

// POC of the picture that slice starts, relative to the one that base starts
// (pic_order_cnt_type 0).
function relativePoc(base: Slice, slice: Slice): number {
    const max_poc_lsb = 1 << base.sps.log2_max_poc_lsb;
    const lowest = (s: Slice) => s.poc_lsb + (s.field_pic ? 0 : Math.min(0, s.delta_poc_bottom));
    return mod(lowest(slice) - lowest(base) + max_poc_lsb / 2, max_poc_lsb) - max_poc_lsb / 2;
}

function sameBytes(a: Uint8Array | undefined, b: Uint8Array): boolean {
    if (a === undefined || a.length !== b.length) {
        return false;
    }
    for (let i = 0; i < a.length; i++) {
        if (a[i] !== b[i]) {
            return false;
        }
    }
    return true;
}

function newFrameStore(frame_num: number): FrameStore {
    return {
        frame_num: frame_num,
        marking: [MARK_UNUSED, MARK_UNUSED],
        poc: [0, 0],
        long_term_frame_idx: -1,
        non_existing: false,
    };
}

function copyFrameStore(store: FrameStore): FrameStore {
    return {
        frame_num: store.frame_num,
        marking: store.marking.slice(0),
        poc: store.poc.slice(0),
        long_term_frame_idx: store.long_term_frame_idx,
        non_existing: store.non_existing,
    };
}

function hasMarking(store: FrameStore, marking: number): boolean {
    return store.marking[0] === marking || store.marking[1] === marking;
}

function unmark(store: FrameStore, parity: number, marking: number): void {
    for (let p = 0; p < 2; p++) {
        if ((parity === PARITY_FRAME || parity === p) && store.marking[p] === marking) {
            store.marking[p] = MARK_UNUSED;
        }
    }
    if (!hasMarking(store, MARK_LONG)) {
        store.long_term_frame_idx = -1;
    }
}

function removeUnusedStores(dpb: Dpb): void {
    const stores: FrameStore[] = [];
    for (let i = 0; i < dpb.stores.length; i++) {
        if (dpb.stores[i].marking[0] !== MARK_UNUSED || dpb.stores[i].marking[1] !== MARK_UNUSED) {
            stores.push(dpb.stores[i]);
        }
    }
    dpb.stores = stores;
}

function frameNumWrap(store: FrameStore, context: PictureContext): number {
    return store.frame_num > context.frame_num ? store.frame_num - context.max_frame_num : store.frame_num;
}

// PicNum / LongTermPicNum of a field: same parity fields get the odd numbers.
function fieldNum(base: number, parity: number, current_parity: number): number {
    return parity === current_parity ? 2 * base + 1 : 2 * base;
}

// With strict_frame, frames need both fields marked (as reference lists
// require); otherwise one is enough (as for marking operations).
function findShortTerm(dpb: Dpb, context: PictureContext, pic_num: number, strict_frame: boolean): RefPic | null {
    for (let i = 0; i < dpb.stores.length; i++) {
        const store = dpb.stores[i];
        const wrap = frameNumWrap(store, context);
        if (context.parity === PARITY_FRAME) {
            const marked = strict_frame
                ? store.marking[0] === MARK_SHORT && store.marking[1] === MARK_SHORT
                : hasMarking(store, MARK_SHORT);
            if (marked && wrap === pic_num) {
                return { store: store, parity: PARITY_FRAME, long_term: false, pic_num: pic_num };
            }
            continue;
        }
        for (let p = 0; p < 2; p++) {
            if (store.marking[p] === MARK_SHORT && fieldNum(wrap, p, context.parity) === pic_num) {
                return { store: store, parity: p, long_term: false, pic_num: pic_num };
            }
        }
    }
    return null;
}

function findLongTerm(dpb: Dpb, context: PictureContext, long_term_pic_num: number, strict_frame: boolean): RefPic | null {
    for (let i = 0; i < dpb.stores.length; i++) {
        const store = dpb.stores[i];
        if (context.parity === PARITY_FRAME) {
            const marked = strict_frame
                ? store.marking[0] === MARK_LONG && store.marking[1] === MARK_LONG
                : hasMarking(store, MARK_LONG);
            if (marked && store.long_term_frame_idx === long_term_pic_num) {
                return { store: store, parity: PARITY_FRAME, long_term: true, pic_num: long_term_pic_num };
            }
            continue;
        }
        for (let p = 0; p < 2; p++) {
            if (store.marking[p] === MARK_LONG &&
                    fieldNum(store.long_term_frame_idx, p, context.parity) === long_term_pic_num) {
                return { store: store, parity: p, long_term: true, pic_num: long_term_pic_num };
            }
        }
    }
    return null;
}

function releaseLongTermFrameIdx(dpb: Dpb, long_term_frame_idx: number, keep: FrameStore | null): void {
    for (let i = 0; i < dpb.stores.length; i++) {
        const store = dpb.stores[i];
        if (store !== keep && hasMarking(store, MARK_LONG) && store.long_term_frame_idx === long_term_frame_idx) {
            unmark(store, PARITY_FRAME, MARK_LONG);
        }
    }
}

function unmarkLongTermOperation(long_term_pic_num: number): MarkingOperation {
    return { op: 2, pic_num_diff: 0, long_term_pic_num: long_term_pic_num, long_term_frame_idx: 0, max_long_term_frame_idx_plus1: 0 };
}

// Applies adaptive reference picture marking (8.2.5.4) and returns the
// operations that remain valid. Operations on pictures that are not in the
// buffer are removed; a removed short-term to long-term conversion keeps its
// side effect of freeing the long-term frame index.
function applyMarking(dpb: Dpb, operations: MarkingOperation[], context: PictureContext): MarkingResult {
    const kept: MarkingOperation[] = [];
    let changed = false;
    let long_term_current = false;
    const field = context.parity !== PARITY_FRAME;
    const curr_pic_num = field ? 2 * context.frame_num + 1 : context.frame_num;

    for (let i = 0; i < operations.length; i++) {
        const operation = operations[i];
        if (operation.op === 1 || operation.op === 3) {
            const target = findShortTerm(dpb, context, curr_pic_num - operation.pic_num_diff, false);
            if (target === null || target.store === null) {
                changed = true;
                if (operation.op === 3) {
                    for (let s = 0; s < dpb.stores.length; s++) {
                        const store = dpb.stores[s];
                        if (!hasMarking(store, MARK_LONG) || store.long_term_frame_idx !== operation.long_term_frame_idx) {
                            continue;
                        }
                        if (!field) {
                            kept.push(unmarkLongTermOperation(store.long_term_frame_idx));
                        } else {
                            for (let p = 0; p < 2; p++) {
                                if (store.marking[p] === MARK_LONG) {
                                    kept.push(unmarkLongTermOperation(fieldNum(store.long_term_frame_idx, p, context.parity)));
                                }
                            }
                        }
                        unmark(store, PARITY_FRAME, MARK_LONG);
                    }
                }
            } else if (operation.op === 1) {
                unmark(target.store, target.parity, MARK_SHORT);
                kept.push(operation);
            } else {
                releaseLongTermFrameIdx(dpb, operation.long_term_frame_idx, target.store);
                for (let p = 0; p < 2; p++) {
                    if ((target.parity === PARITY_FRAME || target.parity === p) && target.store.marking[p] === MARK_SHORT) {
                        target.store.marking[p] = MARK_LONG;
                    }
                }
                target.store.long_term_frame_idx = operation.long_term_frame_idx;
                kept.push(operation);
            }
        } else if (operation.op === 2) {
            const target = findLongTerm(dpb, context, operation.long_term_pic_num, false);
            if (target === null || target.store === null) {
                changed = true;
            } else {
                unmark(target.store, target.parity, MARK_LONG);
                kept.push(operation);
            }
        } else if (operation.op === 4) {
            dpb.max_long_term_frame_idx = operation.max_long_term_frame_idx_plus1 - 1;
            for (let s = 0; s < dpb.stores.length; s++) {
                const store = dpb.stores[s];
                if (hasMarking(store, MARK_LONG) && store.long_term_frame_idx > dpb.max_long_term_frame_idx) {
                    unmark(store, PARITY_FRAME, MARK_LONG);
                }
            }
            kept.push(operation);
        } else if (operation.op === 5) {
            dpb.stores = [];
            dpb.max_long_term_frame_idx = -1;
            kept.push(operation);
        } else if (operation.op === 6) {
            const current = context.current;
            releaseLongTermFrameIdx(dpb, operation.long_term_frame_idx, current);
            for (let p = 0; p < 2; p++) {
                if (context.parity === PARITY_FRAME || context.parity === p) {
                    current.marking[p] = MARK_LONG;
                }
            }
            current.long_term_frame_idx = operation.long_term_frame_idx;
            if (dpb.stores.indexOf(current) < 0) {
                dpb.stores.push(current);
            }
            long_term_current = true;
            kept.push(operation);
        }
        removeUnusedStores(dpb);
    }
    return { operations: kept, changed: changed, long_term_current: long_term_current };
}

// Sliding window reference picture marking (8.2.5.3).
function slidingWindow(dpb: Dpb, context: PictureContext, max_num_ref_frames: number, second_field: boolean): void {
    if (second_field && context.current.marking[1 - context.parity] === MARK_SHORT) {
        return;
    }
    let num_short_term = 0;
    let num_long_term = 0;
    let oldest: FrameStore | null = null;
    let oldest_wrap = 0;
    for (let i = 0; i < dpb.stores.length; i++) {
        const store = dpb.stores[i];
        if (hasMarking(store, MARK_SHORT)) {
            num_short_term++;
            const wrap = frameNumWrap(store, context);
            if (oldest === null || wrap < oldest_wrap) {
                oldest = store;
                oldest_wrap = wrap;
            }
        }
        if (hasMarking(store, MARK_LONG)) {
            num_long_term++;
        }
    }
    if (oldest !== null && num_short_term + num_long_term >= Math.max(max_num_ref_frames, 1)) {
        unmark(oldest, PARITY_FRAME, MARK_SHORT);
        removeUnusedStores(dpb);
    }
}

function sortStores(stores: FrameStore[], key: (store: FrameStore) => number): void {
    // Stable insertion sort; the lists hold at most 16 frames.
    for (let i = 1; i < stores.length; i++) {
        const store = stores[i];
        const value = key(store);
        let j = i - 1;
        while (j >= 0 && key(stores[j]) > value) {
            stores[j + 1] = stores[j];
            j--;
        }
        stores[j + 1] = store;
    }
}

function shortTermEntryPoc(store: FrameStore, field: boolean): number {
    if (!field) {
        return Math.min(store.poc[0], store.poc[1]);
    }
    if (store.marking[0] === MARK_SHORT && store.marking[1] === MARK_SHORT) {
        return Math.min(store.poc[0], store.poc[1]);
    }
    return store.marking[0] === MARK_SHORT ? store.poc[0] : store.poc[1];
}

// Alternates fields starting with the parity of the current field (8.2.4.2.5).
function appendFields(output: RefPic[], stores: FrameStore[], marking: number, context: PictureContext): void {
    const same = context.parity;
    const opposite = 1 - context.parity;
    let i = 0;
    let j = 0;
    for (;;) {
        while (i < stores.length && stores[i].marking[same] !== marking) {
            i++;
        }
        while (j < stores.length && stores[j].marking[opposite] !== marking) {
            j++;
        }
        if (i >= stores.length && j >= stores.length) {
            return;
        }
        if (i < stores.length) {
            output.push(fieldRef(stores[i++], same, marking, context));
        }
        if (j < stores.length) {
            output.push(fieldRef(stores[j++], opposite, marking, context));
        }
    }
}

function fieldRef(store: FrameStore, parity: number, marking: number, context: PictureContext): RefPic {
    const long_term = marking === MARK_LONG;
    const base = long_term ? store.long_term_frame_idx : frameNumWrap(store, context);
    return { store: store, parity: parity, long_term: long_term, pic_num: fieldNum(base, parity, context.parity) };
}

function buildList(short_term: FrameStore[], long_term: FrameStore[], context: PictureContext): RefPic[] {
    const list: RefPic[] = [];
    if (context.parity !== PARITY_FRAME) {
        appendFields(list, short_term, MARK_SHORT, context);
        appendFields(list, long_term, MARK_LONG, context);
        return list;
    }
    for (let i = 0; i < short_term.length; i++) {
        list.push({ store: short_term[i], parity: PARITY_FRAME, long_term: false, pic_num: frameNumWrap(short_term[i], context) });
    }
    for (let i = 0; i < long_term.length; i++) {
        list.push({ store: long_term[i], parity: PARITY_FRAME, long_term: true, pic_num: long_term[i].long_term_frame_idx });
    }
    return list;
}

// Initial reference picture lists (8.2.4.2).
function initialLists(dpb: Dpb, context: PictureContext, poc: number, b_slice: boolean): RefPic[][] {
    const field = context.parity !== PARITY_FRAME;
    const short_term: FrameStore[] = [];
    const long_term: FrameStore[] = [];
    for (let i = 0; i < dpb.stores.length; i++) {
        const store = dpb.stores[i];
        const is_short = field ? hasMarking(store, MARK_SHORT)
            : store.marking[0] === MARK_SHORT && store.marking[1] === MARK_SHORT;
        const is_long = field ? hasMarking(store, MARK_LONG)
            : store.marking[0] === MARK_LONG && store.marking[1] === MARK_LONG;
        if (is_short && !(b_slice && store.non_existing)) {
            short_term.push(store);
        }
        if (is_long) {
            long_term.push(store);
        }
    }
    sortStores(long_term, (store) => store.long_term_frame_idx);
    if (!b_slice) {
        sortStores(short_term, (store) => -frameNumWrap(store, context));
        return [buildList(short_term, long_term, context)];
    }
    const before: FrameStore[] = [];
    const after: FrameStore[] = [];
    for (let i = 0; i < short_term.length; i++) {
        (shortTermEntryPoc(short_term[i], field) <= poc ? before : after).push(short_term[i]);
    }
    sortStores(before, (store) => -shortTermEntryPoc(store, field));
    sortStores(after, (store) => shortTermEntryPoc(store, field));
    const list0 = buildList(before.concat(after), long_term, context);
    const list1 = buildList(after.concat(before), long_term, context);
    if (list1.length > 1 && list0.length === list1.length) {
        let same = true;
        for (let i = 0; i < list0.length && same; i++) {
            same = list0[i].store === list1[i].store && list0[i].parity === list1[i].parity;
        }
        if (same) {
            const first = list1[0];
            list1[0] = list1[1];
            list1[1] = first;
        }
    }
    return [list0, list1];
}

// Modification process for reference picture lists (8.2.4.3). Entries that
// name unavailable pictures get a null store.
function modifyList(initial: (RefPic | null)[], modifications: ListModification[], dpb: Dpb,
                    context: PictureContext): (RefPic | null)[] {
    const count = initial.length;
    const list = initial.slice(0);
    list.push(null);
    const field = context.parity !== PARITY_FRAME;
    const max_pic_num = field ? 2 * context.max_frame_num : context.max_frame_num;
    const curr_pic_num = field ? 2 * context.frame_num + 1 : context.frame_num;
    let pic_num_pred = curr_pic_num;
    let ref_idx = 0;
    for (let m = 0; m < modifications.length && ref_idx < count; m++) {
        const modification = modifications[m];
        let entry: RefPic | null;
        if (modification.idc === 2) {
            entry = findLongTerm(dpb, context, modification.value, true);
            if (entry === null) {
                entry = { store: null, parity: -1, long_term: true, pic_num: modification.value };
            }
        } else {
            const abs_diff = modification.value + 1;
            let pic_num_no_wrap: number;
            if (modification.idc === 0) {
                pic_num_no_wrap = pic_num_pred - abs_diff;
                if (pic_num_no_wrap < 0) {
                    pic_num_no_wrap += max_pic_num;
                }
            } else {
                pic_num_no_wrap = pic_num_pred + abs_diff;
                if (pic_num_no_wrap >= max_pic_num) {
                    pic_num_no_wrap -= max_pic_num;
                }
            }
            pic_num_pred = pic_num_no_wrap;
            const pic_num = pic_num_no_wrap > curr_pic_num ? pic_num_no_wrap - max_pic_num : pic_num_no_wrap;
            entry = findShortTerm(dpb, context, pic_num, true);
            if (entry === null) {
                entry = { store: null, parity: -1, long_term: false, pic_num: pic_num };
            }
        }
        for (let c = count; c > ref_idx; c--) {
            list[c] = list[c - 1];
        }
        list[ref_idx++] = entry;
        let next = ref_idx;
        for (let c = ref_idx; c <= count; c++) {
            const other = list[c];
            if (other === null || other.long_term !== entry.long_term || other.pic_num !== entry.pic_num) {
                list[next++] = other;
            }
        }
    }
    return list.slice(0, count);
}

function writeMarkingOperation(writer: RbspWriter, operation: MarkingOperation): void {
    writer.ue(operation.op);
    if (operation.op === 1 || operation.op === 3) {
        writer.ue(operation.pic_num_diff - 1);
    }
    if (operation.op === 2) {
        writer.ue(operation.long_term_pic_num);
    }
    if (operation.op === 3 || operation.op === 6) {
        writer.ue(operation.long_term_frame_idx);
    }
    if (operation.op === 4) {
        writer.ue(operation.max_long_term_frame_idx_plus1);
    }
}

export class H264RecoveryPointRewriter<T extends H264RecoveryPointAccessUnit> {

    private readonly logger_: H264RecoveryPointLogger | null;
    private warnings_: number = 0;
    private verbose_messages_: number = 0;
    private sps_: (SequenceParameters | undefined)[] = [];
    private pps_: (PictureParameters | undefined)[] = [];
    private sps_data_: (Uint8Array | undefined)[] = [];
    private pps_data_: (Uint8Array | undefined)[] = [];

    private state_: number = STATE_WAITING;
    private convert_later_: boolean = true;
    private later_conversion_: boolean = false;
    private last_conversion_dts_: number = NaN;
    private held_: T[] = [];
    private hold_: Hold | null = null;
    private convert_next_: boolean = false;
    private frame_num_shift_: number = 0;
    // idr_pic_id of the last IDR picture, converted or not, or -1; consecutive
    // IDR pictures must differ in it
    private idr_pic_id_: number = -1;
    private poc_lsb_shift_: number = 0;
    private dpb_: Dpb = { stores: [], max_long_term_frame_idx: -1 };
    private prev_ref_frame_num_: number = 0;
    private prev_poc_msb_: number = 0;
    private prev_poc_lsb_: number = 0;
    private prev_frame_num_: number = 0;
    private prev_frame_num_offset_: number = 0;
    private current_: Picture | null = null;
    private previous_: Picture | null = null;
    private boundary_: boolean = false;
    // Dropping access units after lost data, since the time (DTS) of the first one
    private dropping_: boolean = false;
    private dropping_since_: number = NaN;
    // Whether decoding can restart at the last access unit: it is an IDR
    // picture or a converted random access point, or converting was given up
    private restart_: boolean = false;

    public constructor(logger?: H264RecoveryPointLogger) {
        this.logger_ = logger || null;
    }

    // Re-arms the rewriter, e.g. after a seek or a stream change. Held access
    // units are discarded.
    public reset(): void {
        this.state_ = STATE_WAITING;
        this.convert_later_ = true;
        this.later_conversion_ = false;
        this.last_conversion_dts_ = NaN;
        this.held_ = [];
        this.hold_ = null;
        this.dropping_ = false;
        this.dropping_since_ = NaN;
        this.warnings_ = 0;
        this.verbose_messages_ = 0;
        this.clearPictureState();
    }

    // Takes note that access units were lost before the next one passed to
    // push(), and returns the ones held back so far, which are complete. The
    // following access units are dropped until decoding can restart.
    public discontinuity(): T[] {
        const ready = this.flush();
        if (!this.dropping_) {
            this.verbose('Lost H.264 data, dropping access units until decoding can restart');
            this.dropping_since_ = NaN;
        }
        this.state_ = STATE_WAITING;
        this.later_conversion_ = false;
        this.dropping_ = true;
        this.clearPictureState();
        return ready;
    }

    // Takes an SPS or PPS NAL unit (without start code or length prefix) that
    // is not part of an access unit passed to push().
    public parseParameterSet(nal: Uint8Array): void {
        this.parameterSet(nal, true);
    }

    // Takes the next access unit in decoding order and returns the access
    // units that are ready, also in decoding order. Their units and isKeyframe
    // are rewritten in place; access units with nothing left are not returned.
    // A random access point can be held back until the next picture shows
    // whether it may become an IDR picture.
    public push(access_unit: T): T[] {
        const ready: T[] = [];
        this.pushAccessUnit(access_unit, ready);
        return ready;
    }

    // Returns the access units held back so far, e.g. before a codec change.
    public flush(): T[] {
        const ready: T[] = [];
        // Releasing can hold back a later random access point again
        while (this.held_.length > 0) {
            this.releaseHeld(DECISION_KEEP, ready);
        }
        return ready;
    }

    private pushAccessUnit(access_unit: T, ready: T[]): void {
        if (this.held_.length > 0) {
            if (this.changesParameterSets(access_unit.units)) {
                this.releaseHeld(DECISION_KEEP, ready);
                this.pushAccessUnit(access_unit, ready);
                return;
            }
            this.held_.push(access_unit);
            const decision = this.scanHeld(access_unit.units, 0);
            if (decision !== DECISION_PENDING) {
                this.releaseHeld(decision, ready);
            }
            return;
        }
        if (this.state_ === STATE_REWRITING && this.convert_later_) {
            const hold = this.laterRandomAccessPoint(access_unit.units);
            if (hold !== null) {
                this.held_.push(access_unit);
                this.hold_ = hold;
                // With pic_order_cnt_type 2, output order is decoding order.
                const decision = hold.rap.sps.poc_type === 2
                    ? DECISION_CONVERT : this.scanHeld(access_unit.units, hold.index + 1);
                if (decision !== DECISION_PENDING) {
                    this.releaseHeld(decision, ready);
                }
                return;
            }
        }
        this.rewriteAccessUnit(access_unit, DECISION_NONE, ready);
    }

    private releaseHeld(decision: number, ready: T[]): void {
        const held = this.held_;
        this.held_ = [];
        this.hold_ = null;
        if (decision !== DECISION_CONVERT) {
            this.later_conversion_ = false;
        }
        this.rewriteAccessUnit(held[0], decision, ready);
        for (let i = 1; i < held.length; i++) {
            this.pushAccessUnit(held[i], ready);
        }
    }

    private rewriteAccessUnit(access_unit: T, decision: number, ready: T[]): void {
        const rewriting = this.state_ === STATE_REWRITING;
        if (this.processAccessUnit(access_unit.units, access_unit.isKeyframe, decision)) {
            access_unit.isKeyframe = true;
            this.last_conversion_dts_ = access_unit.dts;
        } else if (rewriting && this.state_ === STATE_REWRITING) {
            // Decoding cannot start at a random access point that was not
            // converted. Unless the converted one is too far back, decoders
            // restarting there are better off. Besides keyframes, Chromium
            // restarts at pictures with a recovery point SEI message.
            const distance = access_unit.dts - this.last_conversion_dts_;
            if (distance >= 0 && distance <= KEYFRAME_DEMOTION_WINDOW &&
                    (removeRecoveryPoints(access_unit.units) || access_unit.isKeyframe)) {
                access_unit.isKeyframe = false;
                this.verbose(`Not marking H.264 access unit at ${access_unit.dts} ms as random access point, decoding cannot start there`);
            }
        }
        if (this.dropping_ && this.dropAfterLoss(access_unit)) {
            return;
        }
        if (access_unit.units.length > 0) {
            ready.push(access_unit);
        }
    }

    // Returns whether the access unit after lost data is to be dropped, as
    // decoding cannot restart there.
    private dropAfterLoss(access_unit: T): boolean {
        if (this.restart_) {
            this.dropping_ = false;
            return false;
        }
        if (isNaN(this.dropping_since_)) {
            this.dropping_since_ = access_unit.dts;
        }
        const waited = access_unit.dts - this.dropping_since_;
        if (!(waited >= 0 && waited < RESTART_TIMEOUT)) {
            this.warn(`No H.264 random access point to restart decoding at after lost data, continuing at ${access_unit.dts} ms`);
            this.dropping_ = false;
            return false;
        }
        return true;
    }

    // Returns the random access point that starts the access unit when it is a
    // candidate for becoming an IDR picture: its recovery point SEI message
    // promises an exact match from this picture on.
    private laterRandomAccessPoint(units: H264RecoveryPointUnit[]): Hold | null {
        let recovery: RecoveryPoint | null = null;
        for (let i = 0; i < units.length; i++) {
            const type = units[i].type;
            if (type === NAL_SPS || type === NAL_PPS) {
                this.parameterSet(units[i].data.subarray(4), true);
            } else if (type === NAL_SEI) {
                recovery = findRecoveryPoint(units[i]) || recovery;
            } else if (type === NAL_END_OF_SEQUENCE || type === NAL_END_OF_STREAM) {
                return null;
            } else if (isSliceNal(type)) {
                if (type !== NAL_SLICE || recovery === null || recovery.recovery_frame_cnt !== 0 || !recovery.exact_match) {
                    return null;
                }
                let first: Slice;
                try {
                    first = this.parseSlice(units[i]);
                } catch (error) {
                    return null;
                }
                if ((this.current_ !== null && isSecondFieldOf(this.current_, first)) ||
                        this.pictureProblem(units, i, first) !== null) {
                    return null;
                }
                return { rap: first, index: i, current: first, second: false, lowest_poc: 0, boundary: false };
            }
        }
        return null;
    }

    // Looks for the first picture after the held random access point and its
    // second field. When that picture precedes the random access point in
    // output order, it is a leading picture of an open GOP: it can need
    // pictures from before the random access point, which an IDR picture would
    // take away.
    private scanHeld(units: H264RecoveryPointUnit[], from: number): number {
        const hold = this.hold_!;
        for (let i = from; i < units.length; i++) {
            const type = units[i].type;
            if (type === NAL_AUD) {
                hold.boundary = true;
                continue;
            }
            if (type === NAL_END_OF_SEQUENCE || type === NAL_END_OF_STREAM) {
                return DECISION_KEEP;
            }
            if (!isSliceNal(type)) {
                continue;
            }
            let slice: Slice;
            try {
                slice = this.parseSlice(units[i]);
            } catch (error) {
                return DECISION_KEEP;
            }
            if (slice.redundant_pic_cnt !== 0 || (!hold.boundary && !startsNewPicture(hold.current, slice))) {
                continue;
            }
            hold.boundary = false;
            const poc = relativePoc(hold.rap, slice);
            if (!hold.second && isSecondFieldSlice(hold.rap, slice)) {
                hold.second = true;
                hold.current = slice;
                hold.lowest_poc = Math.min(hold.lowest_poc, poc);
                continue;
            }
            if (slice.nal_type === NAL_SLICE_IDR) {
                return DECISION_KEEP;
            }
            if (poc < hold.lowest_poc) {
                this.verbose(`Leaving H.264 random access point at frame_num ${hold.rap.frame_num} unchanged, leading pictures follow it (open GOP)`);
                return DECISION_KEEP;
            }
            return DECISION_CONVERT;
        }
        return this.held_.length >= MAX_HELD_ACCESS_UNITS ? DECISION_KEEP : DECISION_PENDING;
    }

    private changesParameterSets(units: H264RecoveryPointUnit[]): boolean {
        for (let i = 0; i < units.length; i++) {
            const type = units[i].type;
            if ((type === NAL_SPS || type === NAL_PPS) && this.parameterSet(units[i].data.subarray(4), false)) {
                return true;
            }
        }
        return false;
    }

    // Returns whether the parameter set differs from the stored one with the
    // same id, and stores it if apply is set.
    private parameterSet(nal: Uint8Array, apply: boolean): boolean {
        const type = nal.length > 0 ? nal[0] & 0x1F : 0;
        if (type !== NAL_SPS && type !== NAL_PPS) {
            return false;
        }
        let id = 0;
        let sps: SequenceParameters | null = null;
        let pps: PictureParameters | null = null;
        try {
            const rbsp = unescapeNal(nal, 0);
            if (type === NAL_SPS) {
                const result = parseSps(rbsp);
                id = result.id;
                sps = result.sps;
            } else {
                const result = parsePps(rbsp);
                id = result.id;
                pps = result.pps;
            }
        } catch (error) {
            if (apply) {
                this.warn(`Ignoring unparsable H.264 ${type === NAL_SPS ? 'SPS' : 'PPS'}: ${error}`);
            }
            return false;
        }
        const stored = type === NAL_SPS ? this.sps_data_ : this.pps_data_;
        if (sameBytes(stored[id], nal)) {
            return false;
        }
        if (apply) {
            stored[id] = new Uint8Array(nal);
            if (sps !== null) {
                this.sps_[id] = sps;
            } else if (pps !== null) {
                this.pps_[id] = pps;
            }
        }
        return true;
    }

    // Rewrites the NAL units of one access unit in place and returns whether a
    // random access point in it became an IDR picture. Dropped units are
    // removed from the array; it is empty when nothing of the access unit
    // remains.
    private processAccessUnit(units: H264RecoveryPointUnit[], keyframe: boolean, decision: number): boolean {
        let converted = false;
        let end_of_sequence = false;
        let first_slice = true;
        let idr = false;
        let recovery_point: RecoveryPoint | null = null;
        const dropped: H264RecoveryPointUnit[] = [];

        this.restart_ = false;
        if (this.current_ !== null) {
            this.current_.units = [];
        }

        for (let i = 0; i < units.length; i++) {
            const unit = units[i];
            const type = unit.type;

            if (type === NAL_END_OF_SEQUENCE || type === NAL_END_OF_STREAM) {
                end_of_sequence = true;
                continue;
            }
            if (type === NAL_SPS || type === NAL_PPS) {
                this.parameterSet(unit.data.subarray(4), true);
                continue;
            }
            if (type === NAL_SLICE_IDR && !idr) {
                // An IDR picture of the stream, which converted ones must differ from
                idr = true;
                try {
                    this.idr_pic_id_ = this.parseSlice(unit).idr_pic_id;
                } catch (error) {
                    this.idr_pic_id_ = -1;
                }
            }
            if (this.state_ === STATE_PASSTHROUGH) {
                continue;
            }
            if (!isSliceNal(type)) {
                if (type === NAL_AUD) {
                    this.boundary_ = true;
                } else if (type === NAL_SEI && this.state_ === STATE_WAITING) {
                    recovery_point = findRecoveryPoint(unit) || recovery_point;
                }
                continue;
            }

            const first = first_slice;
            const recovery = recovery_point;
            first_slice = false;
            recovery_point = null;

            if (this.state_ === STATE_WAITING) {
                if (type === NAL_SLICE_IDR) {
                    this.restart_ = true;
                    this.state_ = STATE_PASSTHROUGH;
                    continue;
                }
                if (recovery !== null || (first && keyframe)) {
                    const verdict = this.start(units, i);
                    this.restart_ = verdict !== START_WAIT;
                    if (verdict === START_GIVE_UP) {
                        this.state_ = STATE_PASSTHROUGH;
                        continue;
                    }
                    if (verdict === START_CONVERTED) {
                        converted = true;
                    }
                }
            } else if (first && decision === DECISION_CONVERT && this.convertLater(unit)) {
                converted = true;
            }

            if (this.state_ === STATE_REWRITING) {
                this.rewriteSlice(unit, dropped);
            }
        }

        if (end_of_sequence) {
            this.state_ = STATE_WAITING;
            this.clearPictureState();
        }

        if (dropped.length > 0) {
            let length = 0;
            let slices = 0;
            for (let i = 0; i < units.length; i++) {
                if (dropped.indexOf(units[i]) < 0) {
                    if (isSliceNal(units[i].type)) {
                        slices++;
                    }
                    units[length++] = units[i];
                }
            }
            units.length = slices > 0 ? length : 0;
        }

        return converted;
    }

    // Decides whether the random access point starting at units[index] becomes
    // the IDR picture that decoding starts with.
    private start(units: H264RecoveryPointUnit[], index: number): number {
        let first: Slice;
        try {
            first = this.parseSlice(units[index]);
        } catch (error) {
            this.warn(`Cannot parse H.264 random access point yet: ${error}`);
            return START_WAIT;
        }
        const problem = this.pictureProblem(units, index, first);
        if (problem !== null) {
            if (problem.fatal) {
                this.warn(`Not rewriting H.264 stream that ${this.dropping_ ? 'restarts after lost data' : 'starts'} without IDR picture: ${problem.reason}`);
                return START_GIVE_UP;
            }
            this.verbose(`Not starting at H.264 random access point (frame_num ${first.frame_num}): ${problem.reason}`);
            return START_WAIT;
        }
        if (this.dropping_) {
            this.verbose(`Restarting H.264 decoding after lost data, converting the random access point at frame_num ${first.frame_num} into an IDR picture`);
        } else {
            this.warn(`H.264 stream starts without IDR picture, converting the random access point at frame_num ${first.frame_num} into one`);
        }
        this.beginConversion(first);
        this.later_conversion_ = false;
        return START_CONVERTED;
    }

    // Converts a held random access point that scanHeld() found suitable.
    private convertLater(unit: H264RecoveryPointUnit): boolean {
        let first: Slice;
        try {
            first = this.parseSlice(unit);
        } catch (error) {
            return false;
        }
        this.verbose(`Converting H.264 random access point at frame_num ${first.frame_num} into an IDR picture`);
        this.beginConversion(first);
        this.later_conversion_ = true;
        return true;
    }

    // Returns why the picture that starts with units[index] cannot become an
    // IDR picture, or null.
    private pictureProblem(units: H264RecoveryPointUnit[], index: number, first: Slice): ConversionProblem | null {
        let problem = conversionProblem(first);
        for (let i = index + 1; i < units.length && problem === null; i++) {
            if (units[i].type === NAL_AUD) {
                break;
            }
            if (!isSliceNal(units[i].type)) {
                continue;
            }
            let slice: Slice;
            try {
                slice = this.parseSlice(units[i]);
            } catch (error) {
                return { reason: `unparsable slice (${error})`, fatal: false };
            }
            if (slice.redundant_pic_cnt === 0 && startsNewPicture(first, slice)) {
                break;
            }
            problem = conversionProblem(slice);
        }
        return problem;
    }

    private beginConversion(first: Slice): void {
        const sps = first.sps;
        this.clearPictureState();
        this.state_ = STATE_REWRITING;
        this.convert_next_ = true;
        this.idr_pic_id_ = this.idr_pic_id_ === IDR_PIC_ID_A ? IDR_PIC_ID_B : IDR_PIC_ID_A;
        this.frame_num_shift_ = first.frame_num;
        this.poc_lsb_shift_ = 0;
        if (sps.poc_type === 0) {
            const lowest = first.field_pic ? 0 : Math.min(0, first.delta_poc_bottom);
            this.poc_lsb_shift_ = mod(first.poc_lsb + lowest, 1 << sps.log2_max_poc_lsb);
        }
    }

    private rewriteSlice(unit: H264RecoveryPointUnit, dropped: H264RecoveryPointUnit[]): void {
        let slice: Slice;
        try {
            slice = this.parseSlice(unit);
        } catch (error) {
            this.warn(`Leaving unparsable H.264 slice unchanged: ${error}`);
            return;
        }

        let picture = this.current_;
        if (picture === null || this.boundary_ ||
                (slice.redundant_pic_cnt === 0 && startsNewPicture(picture.first, slice))) {
            this.boundary_ = false;
            this.finishPicture();
            if (this.state_ !== STATE_REWRITING) {
                return;
            }
            if (slice.nal_type === NAL_SLICE_IDR) {
                this.state_ = STATE_PASSTHROUGH;
                this.clearPictureState();
                return;
            }
            picture = this.startPicture(slice);
        }

        if (picture.drop) {
            dropped.push(unit);
            return;
        }

        let lists: (RefPic[] | null)[] | null = null;
        if (slice.redundant_pic_cnt === 0 && !isIntraSlice(slice.slice_type)) {
            lists = this.checkReferenceLists(slice, picture);
            if (picture.drop) {
                for (let i = 0; i < picture.units.length; i++) {
                    dropped.push(picture.units[i]);
                }
                picture.units = [];
                dropped.push(unit);
                this.verbose(`Dropping leading H.264 picture (POC ${picture.poc}) that needs missing references`);
                return;
            }
        }

        try {
            const data = this.writeSlice(slice, picture, lists);
            picture.units.push(unit);
            unit.data = data;
            if (picture.idr) {
                unit.type = NAL_SLICE_IDR;
            }
        } catch (error) {
            this.warn(`Leaving H.264 slice unchanged: ${error}`);
        }
    }

    private startPicture(slice: Slice): Picture {
        const sps = slice.sps;
        const max_frame_num = 1 << sps.log2_max_frame_num;
        const idr = this.convert_next_;
        this.convert_next_ = false;
        const parity = sliceParity(slice);
        const reference = slice.nal_ref_idc !== 0;
        const frame_num = idr ? 0 : mod(slice.frame_num - this.frame_num_shift_, max_frame_num);

        const previous = this.previous_;
        let store: FrameStore | null = null;
        let second_field = false;
        let drop = false;
        if (!idr && parity !== PARITY_FRAME && previous !== null && previous.parity !== PARITY_FRAME &&
                previous.parity !== parity && !previous.second_field && previous.frame_num === frame_num &&
                previous.reference === reference) {
            second_field = true;
            store = previous.store;
            drop = previous.drop;
        }
        if (store === null) {
            store = newFrameStore(frame_num);
        }

        if (idr) {
            this.dpb_ = { stores: [], max_long_term_frame_idx: -1 };
            this.prev_ref_frame_num_ = 0;
            this.prev_poc_msb_ = 0;
            this.prev_poc_lsb_ = 0;
            this.prev_frame_num_ = 0;
            this.prev_frame_num_offset_ = 0;
        } else if (!second_field && frame_num !== this.prev_ref_frame_num_ &&
                frame_num !== (this.prev_ref_frame_num_ + 1) % max_frame_num) {
            this.fillFrameNumGap(frame_num, sps);
        }

        // Picture order count (8.2.1); type 1 never gets here.
        const field_poc = [0, 0];
        let poc_msb = 0;
        let poc_lsb = 0;
        if (sps.poc_type === 0) {
            const max_poc_lsb = 1 << sps.log2_max_poc_lsb;
            poc_lsb = mod(slice.poc_lsb - this.poc_lsb_shift_, max_poc_lsb);
            const prev_msb = idr ? 0 : this.prev_poc_msb_;
            const prev_lsb = idr ? 0 : this.prev_poc_lsb_;
            if (poc_lsb < prev_lsb && prev_lsb - poc_lsb >= max_poc_lsb / 2) {
                poc_msb = prev_msb + max_poc_lsb;
            } else if (poc_lsb > prev_lsb && poc_lsb - prev_lsb > max_poc_lsb / 2) {
                poc_msb = prev_msb - max_poc_lsb;
            } else {
                poc_msb = prev_msb;
            }
            if (parity !== PARITY_BOTTOM) {
                field_poc[0] = poc_msb + poc_lsb;
                field_poc[1] = field_poc[0] + (parity === PARITY_FRAME ? slice.delta_poc_bottom : 0);
            } else {
                field_poc[1] = poc_msb + poc_lsb;
            }
        } else {
            let frame_num_offset = 0;
            if (!idr) {
                frame_num_offset = this.prev_frame_num_ > frame_num
                    ? this.prev_frame_num_offset_ + max_frame_num : this.prev_frame_num_offset_;
            }
            const temp = idr ? 0 : 2 * (frame_num_offset + frame_num) - (reference ? 0 : 1);
            field_poc[0] = temp;
            field_poc[1] = temp;
            this.prev_frame_num_offset_ = frame_num_offset;
        }
        this.prev_frame_num_ = frame_num;

        const picture: Picture = {
            first: slice,
            parity: parity,
            reference: reference,
            idr: idr,
            frame_num: frame_num,
            poc_msb: poc_msb,
            poc_lsb: poc_lsb,
            field_poc: field_poc,
            poc: parity === PARITY_FRAME ? Math.min(field_poc[0], field_poc[1]) : field_poc[parity],
            store: store,
            second_field: second_field,
            operations: null,
            operations_changed: false,
            mmco5: false,
            drop: drop,
            units: [],
        };

        if (!idr && !second_field && picture.poc < 0 && this.later_conversion_ && this.convert_later_) {
            // A leading picture after all, which may have lost its references.
            this.convert_later_ = false;
            this.warn('H.264 random access point turned out to have leading pictures, no longer converting later ones');
        }

        if (reference && slice.adaptive) {
            for (let i = 0; i < slice.operations.length; i++) {
                if (slice.operations[i].op === 5) {
                    picture.mmco5 = true;
                }
            }
            if (!idr) {
                // Marking happens after the picture is decoded; until then the
                // buffer must stay as it is, so prune on a copy.
                const stores: FrameStore[] = [];
                let current: FrameStore | null = null;
                for (let i = 0; i < this.dpb_.stores.length; i++) {
                    stores.push(copyFrameStore(this.dpb_.stores[i]));
                    if (this.dpb_.stores[i] === store) {
                        current = stores[i];
                    }
                }
                const copy: Dpb = { stores: stores, max_long_term_frame_idx: this.dpb_.max_long_term_frame_idx };
                const result = applyMarking(copy, slice.operations,
                    this.pictureContext(picture, current !== null ? current : copyFrameStore(store)));
                picture.operations = result.operations;
                picture.operations_changed = result.changed;
                if (result.changed) {
                    this.verbose(`Removed H.264 memory management operations on missing pictures (frame_num ${slice.frame_num})`);
                }
            }
        }

        this.current_ = picture;
        return picture;
    }

    private finishPicture(): void {
        const picture = this.current_;
        if (picture === null) {
            return;
        }
        this.current_ = null;
        this.previous_ = picture;
        if (!picture.reference || picture.drop) {
            return;
        }

        const store = picture.store;
        const context = this.pictureContext(picture, store);
        let long_term_current = false;
        if (picture.idr) {
            this.dpb_ = { stores: [], max_long_term_frame_idx: -1 };
        } else if (picture.operations !== null) {
            const result = applyMarking(this.dpb_, picture.operations, context);
            long_term_current = result.long_term_current;
        } else {
            slidingWindow(this.dpb_, context, picture.first.sps.max_num_ref_frames, picture.second_field);
        }

        for (let p = 0; p < 2; p++) {
            if (picture.parity === PARITY_FRAME || picture.parity === p) {
                store.poc[p] = picture.field_poc[p];
                if (!long_term_current) {
                    store.marking[p] = MARK_SHORT;
                }
            }
        }
        if (this.dpb_.stores.indexOf(store) < 0) {
            this.dpb_.stores.push(store);
        }

        this.prev_ref_frame_num_ = picture.frame_num;
        this.prev_poc_msb_ = picture.poc_msb;
        this.prev_poc_lsb_ = picture.poc_lsb;

        if (picture.mmco5) {
            // Everything after memory_management_control_operation 5 is
            // relative to it, as after an IDR picture.
            this.state_ = STATE_PASSTHROUGH;
            this.clearPictureState();
        }
    }

    // Decoding process for gaps in frame_num (8.2.5.2), shortened like FFmpeg
    // does to the frames that can still be in the buffer.
    private fillFrameNumGap(frame_num: number, sps: SequenceParameters): void {
        const max_frame_num = 1 << sps.log2_max_frame_num;
        let unused = (this.prev_ref_frame_num_ + 1) % max_frame_num;
        if (mod(frame_num - unused, max_frame_num) > sps.max_num_ref_frames) {
            unused = mod(frame_num - sps.max_num_ref_frames, max_frame_num);
        }
        this.verbose(`Gap in H.264 frame_num before ${frame_num}`);
        while (unused !== frame_num) {
            const store = newFrameStore(unused);
            store.non_existing = true;
            slidingWindow(this.dpb_, { parity: PARITY_FRAME, frame_num: unused, max_frame_num: max_frame_num, current: store },
                sps.max_num_ref_frames, false);
            store.marking[0] = MARK_SHORT;
            store.marking[1] = MARK_SHORT;
            this.dpb_.stores.push(store);
            if (sps.poc_type === 2 && this.prev_frame_num_ > unused) {
                this.prev_frame_num_offset_ += max_frame_num;
            }
            this.prev_frame_num_ = unused;
            this.prev_ref_frame_num_ = unused;
            unused = (unused + 1) % max_frame_num;
        }
    }

    // Returns replacement lists for lists that contain missing pictures, or
    // null when the slice can stay as it is. Marks the picture for dropping
    // when it is a leading non-reference picture.
    private checkReferenceLists(slice: Slice, picture: Picture): (RefPic[] | null)[] | null {
        const context = this.pictureContext(picture, picture.store);
        const initial = initialLists(this.dpb_, context, picture.poc, slice.slice_type === SLICE_B);
        let repaired: (RefPic[] | null)[] | null = null;
        for (let x = 0; x < initial.length; x++) {
            const list: (RefPic | null)[] = [];
            for (let i = 0; i < slice.num_ref_idx_active[x]; i++) {
                list.push(i < initial[x].length ? initial[x][i] : null);
            }
            const modifications = slice.modifications[x];
            const final = modifications !== null ? modifyList(list, modifications, this.dpb_, context) : list;
            let missing = false;
            let substitute: RefPic | null = null;
            for (let i = 0; i < final.length; i++) {
                const entry = final[i];
                if (entry === null || entry.store === null) {
                    missing = true;
                } else if (substitute === null || (substitute.store!.non_existing && !entry.store.non_existing)) {
                    substitute = entry;
                }
            }
            if (!missing) {
                continue;
            }
            if (!picture.reference && picture.poc < 0) {
                picture.drop = true;
                return null;
            }
            if (substitute === null && initial[x].length > 0) {
                substitute = initial[x][0];
            }
            if (substitute === null) {
                this.warn(`H.264 slice references missing pictures and none is available (frame_num ${slice.frame_num})`);
                continue;
            }
            const fixed: RefPic[] = [];
            for (let i = 0; i < final.length; i++) {
                const entry = final[i];
                fixed.push(entry !== null && entry.store !== null ? entry : substitute);
            }
            if (repaired === null) {
                repaired = [null, null];
            }
            repaired[x] = fixed;
        }
        if (repaired !== null) {
            this.verbose(`Replaced missing H.264 reference pictures (frame_num ${slice.frame_num}, POC ${picture.poc})`);
        }
        return repaired;
    }

    private writeSlice(slice: Slice, picture: Picture, lists: (RefPic[] | null)[] | null): Uint8Array {
        const sps = slice.sps;
        const rbsp = slice.rbsp;
        const frame_num_bits = sps.log2_max_frame_num;
        const poc_bits = sps.poc_type === 0 ? sps.log2_max_poc_lsb : 0;
        const rewrite_marking = slice.nal_ref_idc !== 0 && (picture.idr || picture.operations_changed);

        if (!picture.idr && lists === null && !rewrite_marking) {
            writeBitsAt(rbsp, slice.frame_num_pos, picture.frame_num, frame_num_bits);
            if (poc_bits > 0) {
                writeBitsAt(rbsp, slice.poc_pos, picture.poc_lsb, poc_bits);
            }
            return escapeNal(rbsp);
        }

        const writer = new RbspWriter(rbsp.length + 64);
        writer.bits(picture.idr ? (slice.nal_ref_idc << 5) | NAL_SLICE_IDR : rbsp[0], 8);
        writer.copyBits(rbsp, 8, slice.frame_num_pos);
        writer.bits(picture.frame_num, frame_num_bits);
        writer.copyBits(rbsp, slice.frame_num_pos + frame_num_bits, slice.field_end_pos);
        if (picture.idr) {
            writer.ue(this.idr_pic_id_);
        }
        if (poc_bits > 0) {
            writer.bits(picture.poc_lsb, poc_bits);
        }
        writer.copyBits(rbsp, slice.poc_pos + poc_bits, slice.modification_pos);

        if (lists !== null) {
            this.writeModifications(writer, slice, picture, lists);
        } else {
            writer.copyBits(rbsp, slice.modification_pos, slice.weight_table_pos);
        }
        writer.copyBits(rbsp, slice.weight_table_pos, slice.marking_pos);

        if (slice.nal_ref_idc !== 0) {
            if (picture.idr) {
                writer.bit(0);  // no_output_of_prior_pics_flag
                writer.bit(0);  // long_term_reference_flag
            } else if (picture.operations_changed && picture.operations !== null) {
                writer.bit(1);  // adaptive_ref_pic_marking_mode_flag
                for (let i = 0; i < picture.operations.length; i++) {
                    writeMarkingOperation(writer, picture.operations[i]);
                }
                writer.ue(0);
            } else {
                writer.copyBits(rbsp, slice.marking_pos, slice.marking_end_pos);
            }
        }

        if (slice.pps.entropy_coding_mode) {
            writer.copyBits(rbsp, slice.marking_end_pos, slice.header_end_pos);
            while (!writer.aligned()) {
                writer.bit(1);  // cabac_alignment_one_bit
            }
            writer.copyBytes(rbsp, (slice.header_end_pos + 7) >>> 3, rbsp.length);
        } else {
            writer.copyBits(rbsp, slice.marking_end_pos, stopBitPosition(rbsp));
            writer.bit(1);      // rbsp_stop_one_bit
            while (!writer.aligned()) {
                writer.bit(0);
            }
        }
        return escapeNal(writer.finish());
    }

    // Writes explicit ref_pic_list_modification() commands for repaired lists.
    private writeModifications(writer: RbspWriter, slice: Slice, picture: Picture, lists: (RefPic[] | null)[]): void {
        const field = picture.parity !== PARITY_FRAME;
        const max_frame_num = 1 << slice.sps.log2_max_frame_num;
        const max_pic_num = field ? 2 * max_frame_num : max_frame_num;
        const curr_pic_num = field ? 2 * picture.frame_num + 1 : picture.frame_num;
        const count = slice.slice_type === SLICE_B ? 2 : 1;
        for (let x = 0; x < count; x++) {
            const list = lists[x];
            const original = slice.modifications[x];
            if (list === null) {
                writer.bit(original !== null ? 1 : 0);
                if (original !== null) {
                    for (let i = 0; i < original.length; i++) {
                        writer.ue(original[i].idc);
                        writer.ue(original[i].value);
                    }
                    writer.ue(3);
                }
                continue;
            }
            writer.bit(1);
            let pic_num_pred = curr_pic_num;
            for (let i = 0; i < list.length; i++) {
                const entry = list[i];
                if (entry.long_term) {
                    writer.ue(2);
                    writer.ue(entry.pic_num);
                    continue;
                }
                const pic_num_no_wrap = entry.pic_num < 0 ? entry.pic_num + max_pic_num : entry.pic_num;
                let abs_diff = pic_num_pred - pic_num_no_wrap;
                if (abs_diff <= 0) {
                    abs_diff += max_pic_num;
                }
                writer.ue(0);
                writer.ue(abs_diff - 1);
                pic_num_pred = pic_num_no_wrap;
            }
            writer.ue(3);
        }
    }

    private parseSlice(unit: H264RecoveryPointUnit): Slice {
        const rbsp = unescapeNal(unit.data, 4);
        if (rbsp.length < 2) {
            throw new Error('truncated slice');
        }
        const reader = new RbspReader(rbsp, 8);
        const nal_ref_idc = (rbsp[0] >>> 5) & 3;
        const nal_type = rbsp[0] & 0x1F;
        reader.ue();    // first_mb_in_slice
        const slice_type_value = reader.ue();
        if (slice_type_value > 9) {
            throw new Error('invalid slice_type');
        }
        const slice_type = slice_type_value % 5;
        const pps_id = reader.ue();
        const pps = pps_id < 256 ? this.pps_[pps_id] : undefined;
        if (pps === undefined) {
            throw new Error(`missing PPS ${pps_id}`);
        }
        const sps = this.sps_[pps.sps_id];
        if (sps === undefined) {
            throw new Error(`missing SPS ${pps.sps_id}`);
        }
        if (nal_type === NAL_SLICE_DPA && pps.entropy_coding_mode) {
            throw new Error('data partitioning with CABAC');
        }
        if (sps.separate_colour_plane) {
            reader.bits(2);     // colour_plane_id
        }
        const frame_num_pos = reader.pos;
        const frame_num = reader.bits(sps.log2_max_frame_num);
        let field_pic = 0;
        let bottom_field = 0;
        if (!sps.frame_mbs_only) {
            field_pic = reader.bit();
            if (field_pic) {
                bottom_field = reader.bit();
            }
        }
        const field_end_pos = reader.pos;
        const idr_pic_id = nal_type === NAL_SLICE_IDR ? reader.ue() : 0;
        const poc_pos = reader.pos;
        let poc_lsb = 0;
        let delta_poc_bottom = 0;
        let delta_poc0 = 0;
        let delta_poc1 = 0;
        if (sps.poc_type === 0) {
            poc_lsb = reader.bits(sps.log2_max_poc_lsb);
            if (pps.bottom_field_pic_order_in_frame_present && !field_pic) {
                delta_poc_bottom = reader.se();
            }
        } else if (sps.poc_type === 1 && !sps.delta_pic_order_always_zero) {
            delta_poc0 = reader.se();
            if (pps.bottom_field_pic_order_in_frame_present && !field_pic) {
                delta_poc1 = reader.se();
            }
        }
        const redundant_pic_cnt = pps.redundant_pic_cnt_present ? reader.ue() : 0;
        if (slice_type === SLICE_B) {
            reader.bit();   // direct_spatial_mv_pred_flag
        }
        const num_ref_idx_active = [0, 0];
        const list_count = slice_type === SLICE_B ? 2 : (isIntraSlice(slice_type) ? 0 : 1);
        if (list_count > 0) {
            num_ref_idx_active[0] = pps.num_ref_idx_active[0];
            if (list_count > 1) {
                num_ref_idx_active[1] = pps.num_ref_idx_active[1];
            }
            if (reader.bit()) {     // num_ref_idx_active_override_flag
                num_ref_idx_active[0] = reader.ue() + 1;
                if (list_count > 1) {
                    num_ref_idx_active[1] = reader.ue() + 1;
                }
            }
        }
        const max_refs = field_pic ? 32 : 16;
        if (num_ref_idx_active[0] > max_refs || num_ref_idx_active[1] > max_refs) {
            throw new Error('invalid num_ref_idx_active');
        }

        const modification_pos = reader.pos;
        const modifications: (ListModification[] | null)[] = [null, null];
        for (let x = 0; x < list_count; x++) {
            if (!reader.bit()) {
                continue;
            }
            const list: ListModification[] = [];
            for (;;) {
                const idc = reader.ue();
                if (idc === 3) {
                    break;
                }
                if (idc > 2 || list.length >= num_ref_idx_active[x]) {
                    throw new Error('invalid ref_pic_list_modification');
                }
                list.push({ idc: idc, value: reader.ue() });
            }
            modifications[x] = list;
        }

        const weight_table_pos = reader.pos;
        if ((pps.weighted_pred && (slice_type === SLICE_P || slice_type === SLICE_SP)) ||
                (pps.weighted_bipred_idc === 1 && slice_type === SLICE_B)) {
            reader.ue();    // luma_log2_weight_denom
            if (sps.chroma_array_type !== 0) {
                reader.ue();
            }
            for (let x = 0; x < list_count; x++) {
                for (let i = 0; i < num_ref_idx_active[x]; i++) {
                    if (reader.bit()) {
                        reader.se();
                        reader.se();
                    }
                    if (sps.chroma_array_type !== 0 && reader.bit()) {
                        reader.se();
                        reader.se();
                        reader.se();
                        reader.se();
                    }
                }
            }
        }

        const marking_pos = reader.pos;
        let adaptive = 0;
        const operations: MarkingOperation[] = [];
        if (nal_ref_idc !== 0) {
            if (nal_type === NAL_SLICE_IDR) {
                reader.bit();   // no_output_of_prior_pics_flag
                reader.bit();   // long_term_reference_flag
            } else {
                adaptive = reader.bit();
                while (adaptive) {
                    const op = reader.ue();
                    if (op === 0) {
                        break;
                    }
                    if (op > 6 || operations.length >= 66) {
                        throw new Error('invalid dec_ref_pic_marking');
                    }
                    const operation: MarkingOperation = {
                        op: op, pic_num_diff: 0, long_term_pic_num: 0, long_term_frame_idx: 0, max_long_term_frame_idx_plus1: 0,
                    };
                    if (op === 1 || op === 3) {
                        operation.pic_num_diff = reader.ue() + 1;
                    }
                    if (op === 2) {
                        operation.long_term_pic_num = reader.ue();
                    }
                    if (op === 3 || op === 6) {
                        operation.long_term_frame_idx = reader.ue();
                    }
                    if (op === 4) {
                        operation.max_long_term_frame_idx_plus1 = reader.ue();
                    }
                    operations.push(operation);
                }
            }
        }
        const marking_end_pos = reader.pos;

        if (pps.entropy_coding_mode && !isIntraSlice(slice_type)) {
            reader.ue();    // cabac_init_idc
        }
        reader.se();        // slice_qp_delta
        if (slice_type === SLICE_SP || slice_type === SLICE_SI) {
            if (slice_type === SLICE_SP) {
                reader.bit();   // sp_for_switch_flag
            }
            reader.se();        // slice_qs_delta
        }
        if (pps.deblocking_filter_control_present) {
            if (reader.ue() !== 1) {
                reader.se();
                reader.se();
            }
        }
        if (pps.num_slice_groups_minus1 > 0 && pps.slice_group_map_type >= 3 && pps.slice_group_map_type <= 5) {
            reader.bits(ceilLog2(sps.pic_size_in_map_units / pps.slice_group_change_rate + 1));
        }

        return {
            nal_ref_idc: nal_ref_idc,
            nal_type: nal_type,
            slice_type: slice_type,
            pps_id: pps_id,
            sps: sps,
            pps: pps,
            frame_num: frame_num,
            field_pic: field_pic,
            bottom_field: bottom_field,
            idr_pic_id: idr_pic_id,
            poc_lsb: poc_lsb,
            delta_poc_bottom: delta_poc_bottom,
            delta_poc0: delta_poc0,
            delta_poc1: delta_poc1,
            redundant_pic_cnt: redundant_pic_cnt,
            num_ref_idx_active: num_ref_idx_active,
            modifications: modifications,
            adaptive: adaptive,
            operations: operations,
            frame_num_pos: frame_num_pos,
            field_end_pos: field_end_pos,
            poc_pos: poc_pos,
            modification_pos: modification_pos,
            weight_table_pos: weight_table_pos,
            marking_pos: marking_pos,
            marking_end_pos: marking_end_pos,
            header_end_pos: reader.pos,
            rbsp: rbsp,
        };
    }

    private pictureContext(picture: Picture, current: FrameStore): PictureContext {
        return {
            parity: picture.parity,
            frame_num: picture.frame_num,
            max_frame_num: 1 << picture.first.sps.log2_max_frame_num,
            current: current,
        };
    }

    private clearPictureState(): void {
        this.convert_next_ = false;
        this.dpb_ = { stores: [], max_long_term_frame_idx: -1 };
        this.prev_ref_frame_num_ = 0;
        this.prev_poc_msb_ = 0;
        this.prev_poc_lsb_ = 0;
        this.prev_frame_num_ = 0;
        this.prev_frame_num_offset_ = 0;
        this.current_ = null;
        this.previous_ = null;
        this.boundary_ = false;
    }

    private warn(message: string): void {
        if (this.logger_ === null || this.warnings_ >= MAX_MESSAGES) {
            return;
        }
        this.warnings_++;
        this.logger_.warn(this.warnings_ === MAX_MESSAGES ? `${message} (further warnings suppressed)` : message);
    }

    private verbose(message: string): void {
        if (this.logger_ === null || this.verbose_messages_ >= MAX_MESSAGES) {
            return;
        }
        this.verbose_messages_++;
        this.logger_.verbose(this.verbose_messages_ === MAX_MESSAGES ? `${message} (further messages suppressed)` : message);
    }

}
