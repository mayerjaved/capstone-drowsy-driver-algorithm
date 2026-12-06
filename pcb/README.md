# DrowsyDriver PCB: Raspberry Pi CM4 carrier (Pi_Board V2)

A custom 4-layer board that runs the drowsy-driver detection code in this repo on a
Raspberry Pi Compute Module 4. It powers from a car's 12 V supply and connects the camera,
audio alert, GPS and storage. Designed in KiCad 7.

The design is two 55 × 40 mm boards on one panel (the same footprint as the CM4), stacked and
joined by board-to-board connectors (J7/J8 ↔ J9/J10):

- **CM4 carrier:** the Compute Module 4 on top. The back holds power, storage and camera I/O.
- **I/O board:** the 12 V DC jack, speaker, buzzer, GPS and user controls.

| Top | Bottom (viewed from below) |
|---|---|
| ![Top side](images/pcb-front.svg) | ![Bottom side](images/pcb-back.svg) |

All four copper layers (red: top, yellow/orange: inner, blue: bottom):

![Copper layout](images/pcb-layout.svg)

## What's on the board

| Function | Parts |
|---|---|
| Compute | Raspberry Pi CM4 (Module1), Hirose DF40 board-to-board connectors |
| Power | 12 V DC jack (J2) → AP64501 5 A synchronous buck (U2, L1) to 5 V; CM4 supplies 3.3 V |
| Driver camera | MIPI CSI-2 15-pin FFC (J4), and a 4-pin USB 2.0 port for a USB camera (J11) with TPD2EUSB30 ESD protection (U1) next to the connector |
| Storage | microSD card slot (J1) for CM4 Lite modules, with an RT9742 power switch (U3) the CM4 uses to power the card |
| Audio alert | MAX98357A I2S class-D amplifier (U7) + speaker connector (J5), plus a 12 V buzzer (LS2) switched by a PC817 optocoupler (U5) with a volume trim pot (VR1) |
| Microphone | SPH0645LM4H I2S MEMS microphone (MK2) |
| GPS | Quectel L86-M33 module (U4) with chip antenna (AE1) and matching network (L2, C14) |
| Controls / misc | On/off switch input (SW1), 5 V fan header (J6) |

USB 2.0 and the CSI-2 data and clock lanes are routed as differential pairs, with length-tuning meanders.

## Files

| File | What it is |
|---|---|
| `Pi_Board.kicad_pro` | KiCad project, open this |
| `Pi_Board.kicad_sch` | Schematic |
| `Pi_Board.kicad_pcb` | PCB layout (4 layers: F.Cu, In1.Cu, In2.Cu, B.Cu) |
| `images/` | SVG renders of the layout, generated from `Pi_Board.kicad_pcb` |

Open `Pi_Board.kicad_pro` in KiCad 7 or later. Symbols and footprints are embedded in the schematic and
PCB files, so both open without extra libraries. The vendor symbol, footprint and 3D-model libraries
(SnapEDA, Ultra Librarian) are not included, because their licences don't allow
redistributing them. The 3D viewer will show those parts without bodies.
