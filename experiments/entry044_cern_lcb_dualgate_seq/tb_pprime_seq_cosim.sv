/*
 * tb_pprime_seq_cosim.sv - Matching 10-Phase Sequential Co-Simulation Testbench
 * for clean-room Halbwachs P' Wrapper (lcb_c68_observer_pprime #(.FELIG_2017_K0K2_SWAP(1'b1))).
 * Drives the EXACT SAME 10-phase frame stream as tb_cern_lcb_seq_cosim.vhd (GHDL).
 */
`timescale 1ns/1ps
`default_nettype none

module tb_pprime_seq_cosim;
    reg        clk40 = 1'b0;
    reg        rst_n = 1'b0;
    reg        frame_locked = 1'b0;
    reg        sym_strobe = 1'b0;
    reg  [7:0] rx_byte = 8'h00;

    wire [5:0] dec_data;
    wire [3:0] dec_k;
    wire [3:0] a_tau;
    wire       commit_o;
    wire       defer_o;
    wire       resync_o;
    wire       grammar_rescue;
    wire       bcr_commit;
    wire       ok_safety;

    lcb_c68_observer_pprime #(
        .FELIG_2017_K0K2_SWAP(1'b1)
    ) dut (
        .clk40_i          (clk40),
        .rst_n_i          (rst_n),
        .frame_locked_i   (frame_locked),
        .sym_strobe_i     (sym_strobe),
        .rx_byte_i        (rx_byte),
        .dec_data_o       (dec_data),
        .dec_k_o          (dec_k),
        .a_tau_o          (a_tau),
        .commit_o         (commit_o),
        .defer_o          (defer_o),
        .resync_o         (resync_o),
        .grammar_rescue_o (grammar_rescue),
        .bcr_commit_o     (bcr_commit),
        .ok_safety_o      (ok_safety)
    );

    always #12.5 clk40 = ~clk40;

    localparam [7:0] K0_FELIG = 8'h78;
    localparam [7:0] K1_FELIG = 8'h55;
    localparam [7:0] K3_FELIG = 8'h6A;
    localparam [7:0] D00_BYTE = 8'h59;
    localparam [7:0] D03_BYTE = 8'hC3;
    localparam [7:0] D05_BYTE = 8'hC5;
    localparam [7:0] D32_BCR  = 8'h63;
    localparam [7:0] D40_L0AB = 8'hE8;

    /* Per-phase counters (phases 1..10) */
    integer ph_bcr[1:10];
    integer ph_commit[1:10];
    integer ph_defer[1:10];
    integer ph_resync[1:10];
    integer ph_rescue[1:10];
    integer ph_unrescued_err[1:10];
    integer ph_ok_all[1:10];
    integer ph_lock_min[1:10];
    integer ph_lock_end[1:10];

    integer lock_cnt;
    integer cur_phase;
    integer i, b, p;
    reg [7:0] k1_seu;

    task automatic step_symbol(input [7:0] sym, input integer phase);
        reg unrescued_err;
        begin
            rx_byte = sym;
            sym_strobe = 1'b1;
            #1; /* settle combinational outputs before posedge */
            if (!ok_safety) ph_ok_all[phase] = 0;
            if (bcr_commit) ph_bcr[phase] = ph_bcr[phase] + 1;
            if (commit_o) ph_commit[phase] = ph_commit[phase] + 1;
            if (defer_o) ph_defer[phase] = ph_defer[phase] + 1;
            if (resync_o) ph_resync[phase] = ph_resync[phase] + 1;
            if (grammar_rescue) ph_rescue[phase] = ph_rescue[phase] + 1;

            /* An unrescued symbol error is resync_o OR (defer_o && !grammar_rescue)
             * OR illegal K1 in Symbol0 */
            unrescued_err = resync_o || (defer_o && !grammar_rescue) ||
                            (dut.fs_state_q == 2'd1 && commit_o && dec_k[1]);
            if (unrescued_err) begin
                ph_unrescued_err[phase] = ph_unrescued_err[phase] + 1;
                if (frame_locked && lock_cnt > 0) lock_cnt = lock_cnt - 1;
                if (lock_cnt == 0) frame_locked = 1'b0;
            end
            if (!frame_locked) ph_lock_min[phase] = 0;
            ph_lock_end[phase] = frame_locked ? 1 : 0;

            @(posedge clk40);
            #1;
            sym_strobe = 1'b0;
            @(posedge clk40);
            #1;
        end
    endtask

    task automatic send_frame(input [7:0] s0, input [7:0] s1, input integer phase);
        begin
            step_symbol(s0, phase);
            step_symbol(s1, phase);
            /* Mirror lcb_frame_sync LockedSymb1 lock_count recovery on clean frame */
            if (frame_locked && lock_cnt < 15) begin
                if (!(resync_o || (defer_o && !grammar_rescue))) lock_cnt = lock_cnt + 1;
            end
            ph_lock_end[phase] = frame_locked ? 1 : 0;
        end
    endtask

    task automatic drain_idles(input integer n, input integer phase);
        integer k;
        begin
            for (k = 0; k < n; k = k + 1) send_frame(K0_FELIG, K1_FELIG, phase);
        end
    endtask

    initial begin
        for (p = 1; p <= 10; p = p + 1) begin
            ph_bcr[p] = 0;
            ph_commit[p] = 0;
            ph_defer[p] = 0;
            ph_resync[p] = 0;
            ph_rescue[p] = 0;
            ph_unrescued_err[p] = 0;
            ph_ok_all[p] = 1;
            ph_lock_min[p] = 1;
            ph_lock_end[p] = 1;
        end

        rst_n = 1'b0;
        frame_locked = 1'b0;
        sym_strobe = 1'b0;
        lock_cnt = 0;
        repeat (4) @(posedge clk40);
        rst_n = 1'b1;

        /* Phase 1: Acquire Lock (22 IDLE frames; lock asserts on Symbol1 of frame 15,
         * matching CERN lcb_frame_sync PreLockSymb1 -> LockedNib0 alignment so frame 16
         * starts cleanly in ST_SYMBOL0). */
        for (i = 0; i < 22; i = i + 1) begin
            step_symbol(K0_FELIG, 1);
            if (i == 15) begin
                frame_locked = 1'b1;
                lock_cnt = 15;
            end
            step_symbol(K1_FELIG, 1);
            if (frame_locked && lock_cnt < 15) lock_cnt = lock_cnt + 1;
            ph_lock_end[1] = frame_locked ? 1 : 0;
        end

        /* Phase 2: Clean BCR + L0A frame (D40=0xE8, D05=0xC5) + 3 IDLE */
        send_frame(D40_L0AB, D05_BYTE, 2);
        drain_idles(3, 2);

        /* Phase 3: Clean K3 Fast Command (K3=0x6A, D03=0xC3) + 3 IDLE */
        send_frame(K3_FELIG, D03_BYTE, 3);
        drain_idles(3, 3);

        /* Phase 4: 1-bit SEU on K3 -> r=0x6B (BCR Hazard!) + 3 IDLE */
        send_frame(8'h6B, D03_BYTE, 4);
        drain_idles(3, 4);

        /* Phase 5: Clock-starved punctured holes 0x0F and 0xF0 + 3 IDLE each */
        send_frame(8'h0F, K1_FELIG, 5);
        drain_idles(3, 5);
        send_frame(8'hF0, K1_FELIG, 5);
        drain_idles(3, 5);

        /* Phase 6: Illegal K1=0x55 in Symbol0 + 3 IDLE */
        send_frame(K1_FELIG, K1_FELIG, 6);
        drain_idles(3, 6);

        /* Phase 7: All 8 single-bit SEUs inside WaitK1 (K0=0x78, K1 ^ (1<<b)) + 2 IDLE each */
        for (b = 0; b < 8; b = b + 1) begin
            k1_seu = K1_FELIG ^ (8'h01 << b);
            send_frame(K0_FELIG, k1_seu, 7);
            drain_idles(2, 7);
        end

        /* Phase 8: Balanced 2-bit Alias Witness (D08=0x69 -> D32=0x63 BCR_ONLY!) */
        send_frame(D32_BCR, D00_BYTE, 8);
        drain_idles(3, 8);

        /* Phase 9: 20-frame consecutive WaitK1 1-bit SEU storm */
        for (i = 0; i < 20; i = i + 1) begin
            k1_seu = K1_FELIG ^ (8'h01 << (i % 8));
            send_frame(K0_FELIG, k1_seu, 9);
        end
        drain_idles(2, 9);

        /* Phase 10: 20-frame consecutive dual-symbol hole storm (0x0F, 0xF0) */
        for (i = 0; i < 20; i = i + 1) begin
            send_frame(8'h0F, 8'hF0, 10);
        end
        drain_idles(1, 10);

        $display("PHASE,BCR_COMMIT,COMMIT,DEFER,RESYNC,RESCUE,UNRESCUED_ERR,OK_ALL,LOCKED_MIN,LOCKED_END");
        for (p = 1; p <= 10; p = p + 1) begin
            $display("%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d",
                p, ph_bcr[p], ph_commit[p], ph_defer[p], ph_resync[p],
                ph_rescue[p], ph_unrescued_err[p], ph_ok_all[p], ph_lock_min[p], ph_lock_end[p]);
        end
        $finish;
    end
endmodule
`default_nettype wire
