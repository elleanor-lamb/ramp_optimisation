from typing import TYPE_CHECKING
import numpy as np

from blond import (
    Beam,
    DriftSimple,
    MagneticCyclePerTurn,
    Ring,
    Simulation,
    SingleHarmonicCavity,
    StaticProfile,
    mu_plus,
    proton,
    BunchObservation,
    CavityPhaseObservation,
    BiGaussian
)


from helper_functions import load_config_from_json

if TYPE_CHECKING:
    pass


def energy_ramp_simulation(energy_ramp, phi_s):
    # load parameters from json
    rcs_params = load_config_from_json(
        "../MuColAccelerationParameters/RCS_parameters/RCS1.json"
    )
    N_TURNS = rcs_params['number_of_turns']
    # calculate parameters
    transition_gamma = 1 / np.sqrt(rcs_params["momentum_compaction"])
    n_sections = 2
    voltage_per_section = rcs_params["number_of_cavities"] * 30e6 / n_sections

    # define energy ramp
    # energy_ramp = np.linspace(rcs_params["E_inj"], rcs_params["E_ext"], N_TURNS)
    # compute voltage


    # initiate ring
    ring = Ring(circumference=rcs_params["radius"] * 2 * np.pi)

    energy_cycle = MagneticCyclePerTurn(
        reference_particle=mu_plus,
        value_init=rcs_params["E_inj"],
        values_after_turn=energy_ramp,
        in_unit="momentum",
    )

    n_cavities = n_sections


    one_turn_model = []
    for cavity_i in range(n_cavities):
        cavity = SingleHarmonicCavity(
            section_index=cavity_i,
        )
        profile = StaticProfile(
            cut_left=0, cut_right=1, n_bins=256, section_index=cavity_i
        )
        cavity.voltage = voltage_per_section
        cavity.phi_rf = phi_s
        cavity.harmonic = rcs_params["harmonic"]
        one_turn_model.extend(
            [
                cavity,
                DriftSimple(
                    transition_gamma=transition_gamma,
                    orbit_length=ring.circumference / n_cavities,
                    section_index=cavity_i,
                ),
                profile,
            ]
        )

    ring.add_elements(one_turn_model, reorder=False)
    sim = Simulation(ring=ring, magnetic_cycle=energy_cycle)
    sim.print_one_turn_execution_order()


    beam1 = Beam(
        n_particles=rcs_params['bunch_population'],
        particle_type=proton,
    )

    zmax = ring.circumference / (2 * rcs_params["harmonic"])

    total_cavity  = SingleHarmonicCavity(
            section_index=cavity_i,
        )

    total_cavity.voltage = voltage_per_section
    total_cavity.phi_rf = 135
    total_cavity.harmonic = rcs_params["harmonic"]

    sim.prepare_beam(beam=beam1,
                preparation_routine=BiGaussian(
                sigma_dt=zmax/43,
                reinsertion=False,
                seed=1,
                n_macroparticles=1e3,
                ))

    phase_observation = CavityPhaseObservation(
        each_turn_i=1,
        cavity=sim.ring.elements.get_element(
            class_=SingleHarmonicCavity, section_i=0
        ),
    )
    bunch_observation = BunchObservation(each_turn_i=1)

    sim.run_simulation(
        beams=(beam1,),
        turn_i_init=0,
        n_turns=N_TURNS,
        observe=[phase_observation, bunch_observation],
    )


    ANIMATE = True
    if ANIMATE:
        emittances = []

        for i in range(N_TURNS):

            dt = bunch_observation.dts[i, :]
            dE = bunch_observation.dEs[i, :]

            dt_sig = np.std(dt)
            dE_sig = np.std(dE)
            emit = dE_sig * dt_sig * 4 * np.pi
            emittances.append(emit)

    return (emittances[-1]/emittances[0])