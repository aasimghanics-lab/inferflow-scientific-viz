# Inferflow Scientific Visualization Pipeline

A ParaView-equivalent scientific visualization pipeline built for Inferflow's AI research infrastructure, demonstrating CFD data analysis and multi-field scientific visualization.

## Overview

Generates and visualizes synthetic CFD (Computational Fluid Dynamics) simulation data for a NACA 0012 airfoil, replicating core ParaView workflows for AI training data generation.

## Features

### Flow Field Visualization
- Velocity magnitude contours with colormap rendering
- Pressure field distribution (Bernoulli-based)
- Vorticity field (curl of velocity)
- Temperature field (adiabatic approximation)

### Vector Field Analysis
- Streamline tracing with velocity-colored lines
- Vector field quiver plots
- Seed point-based particle tracing

### Aerodynamic Analysis
- Pressure coefficient (Cp) distribution along airfoil surfaces
- Upper/lower surface comparison
- Lift, drag, and moment coefficient computation (CL, CD, CM)
- L/D ratio analysis

### Cross-Section Profiles
- Velocity and pressure profiles at multiple chord positions (x = -0.5c, 0.5c, 1.5c, 2.5c)
- Multi-variable overlay per slice

### Simulation Report
- Reynolds number, Mach number, AoA
- Grid statistics
- Flow condition summary

## Screenshot

![Scientific Visualization Pipeline](screenshots/scientific_viz_pipeline.png)

## Tech Stack

- Python 3.12
- NumPy (field generation, array operations)
- SciPy (interpolation, smoothing)
- Matplotlib (multi-panel rendering, contour/vector/streamline plots)

## Equivalent Tools

This pipeline replicates workflows from:
- **ParaView** (volume rendering, streamlines, contour plots)
- **VisIt** (multi-field visualization, cross-section analysis)
- **Tecplot** (CFD post-processing, Cp distributions)
- **EnSight / FieldView** (aerodynamic analysis dashboards)

## Use Case

Built as part of Inferflow's AI training data generation pipeline — producing synthetic CFD visualization datasets for frontier model training in scientific computing domains.
