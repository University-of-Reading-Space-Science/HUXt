"""
These classes and functions contain the core functionality of the HUXt numerical model. They are
used to set up HUXt, run HUXt, and save and load the results.
"""

import copy
import errno
import os
import warnings
from pathlib import Path

import astropy.units as u
import h5py
import numpy as np
from appdirs import user_data_dir
from astropy.time import Time, TimeDelta
from numba import jit
from sunpy.coordinates import sun

# Units needed
day = u.day
km = u.km
seconds = u.s
km_per_s = km / seconds
rad = u.rad
deg = u.deg
solRad = u.solRad

empty_array = np.array([])

class Observer:
    """
    A class returning the HEEQ and Carrington coordinates of a specified Planet or spacecraft,
    for a given set of times. Planets include the inner planets out to Saturn. The ephemeris data
    for Jupiter and Saturn correspond to the Jupiter system barycenter and Saturn system
    barycenter. Spacecraft include ACE, STEREO-A, STEREO-B, Parker Solar Probe, and Solar Orbiter.
    The ephemeris data are downloaded from JPL Horizons. Planetary positions are linearly
    interpolated from a 12-hour resolution ephemeris that spans 1974-01-01 until 2029-01-01.
    Spacecraft positions are linearly interpolated from a 3-hour resolution ephemeris that spans
    the available duration on JPL Horizons for each mission. JPL Horizons only provides ACE and
    STEREO-A data for short windows into the future (~70 and ~100 days, respectively). And so the
    ephemeris file may need to be periodically updated. The ephemeris data can be updated using
    the huxt/scripts/generate_huxt_ephemeris.py script.

    Attributes:
        body: String name of the planet or spacecraft.
        lat: HEEQ latitude of the body at all values of time.
        lat_c: Carrington latitude of the body at all values of time.
        lat_hae: HAE latitude of body at all values of time
        lon: HEEQ longitude of body at all values of time.
        lon_c: Carrington longitude of body at all values of time.
        lon_hae: HAE longitude of body at all values of time
        r: HEEQ radius of body at all values of time.
        r_c: Carrington radius of the body at all values of time.
        r_hae: HAE radius of the body at all values of time.
        time: Array of Astropy Times
    """

    def __init__(self, body, times):
        """
        body: String indicating which body to look up the positions of.
        times: A list/array of Astropy Times to interpolate the coordinate of the selected body.
        """
        craft = ["ACE", "STA", "STB", "PSP", "SOLO", "ULYSSES"]
        planets = ["MERCURY", "VENUS", "EARTH", "MARS", "JUPITER", "SATURN"]
        bodies = planets + craft
        if body.upper() in bodies:
            self.body = body.upper()
        else:
            print(f"Warning, body {body} not recognised.")
            print(f"Only {bodies} are valid.")
            print("Defaulting to Earth")
            self.body = "EARTH"

        # Get the path to the ephemeris file and open
        dirs = _setup_dirs_()
        ephem = h5py.File(dirs["ephemeris"], "r")

        # Now get observer's coordinates
        all_time = Time(ephem[self.body]["HEEQ"]["time"], format="jd")

        # STEREO-A and ACE have shorter lengths of ephemeris data. Check requested times
        # Check that all requested times fall within the span of the ephemeris.
        if np.any(times < all_time[0]) or np.any(times > all_time[-1]):
            raise ValueError(
                f"{body} ephemeris spans {all_time[0].isot} to {all_time[-1].isot}."
                f" One or more requested times fall outside this range."
                f" Updating the HUXt ephemeris file may resolve this issue."
            )

        # Pad out the window to account for single values being passed.
        # Need at least 2 extra vals either side for interplation to be robust.
        if self.body in craft:
            dt = TimeDelta(8 * 60 * 60, format="sec")  # craft ephem is 4 hourly
        elif self.body in planets:
            dt = TimeDelta(24 * 60 * 60, format="sec")  # planet ephem is 12 hourly

        id_epoch = (all_time >= (times.min() - dt)) & (all_time <= (times.max() + dt))
        epoch_time = all_time[id_epoch]

        self.time = times
        if len(epoch_time.jd) == 0:
            self.r = np.ones(len(self.time)) * np.nan
            self.lon = np.ones(len(self.time)) * np.nan
            self.lat = np.ones(len(self.time)) * np.nan

            self.r_hae = np.ones(len(self.time)) * np.nan
            self.lon_hae = np.ones(len(self.time)) * np.nan
            self.lat_hae = np.ones(len(self.time)) * np.nan

            self.r_c = np.ones(len(self.time)) * np.nan
            self.lon_c = np.ones(len(self.time)) * np.nan
            self.lat_c = np.ones(len(self.time)) * np.nan

        else:
            r = ephem[self.body]["HEEQ"]["radius"][id_epoch]
            self.r = np.interp(times.jd, epoch_time.jd, r, left=np.nan, right=np.nan)
            self.r = (self.r * u.km).to(u.solRad)

            lon = np.deg2rad(ephem[self.body]["HEEQ"]["longitude"][id_epoch])
            lon = np.unwrap(lon)
            self.lon = np.interp(
                times.jd, epoch_time.jd, lon, left=np.nan, right=np.nan
            )
            self.lon = zerototwopi(self.lon)
            self.lon = self.lon * u.rad

            lat = np.deg2rad(ephem[self.body]["HEEQ"]["latitude"][id_epoch])
            self.lat = np.interp(
                times.jd, epoch_time.jd, lat, left=np.nan, right=np.nan
            )
            self.lat = self.lat * u.rad

            r = ephem[self.body]["HAE"]["radius"][id_epoch]
            self.r_hae = np.interp(
                times.jd, epoch_time.jd, r, left=np.nan, right=np.nan
            )
            self.r_hae = (self.r_hae * u.km).to(u.solRad)

            lon = np.deg2rad(ephem[self.body]["HAE"]["longitude"][id_epoch])
            lon = np.unwrap(lon)
            self.lon_hae = np.interp(
                times.jd, epoch_time.jd, lon, left=np.nan, right=np.nan
            )
            self.lon_hae = zerototwopi(self.lon_hae)
            self.lon_hae = self.lon_hae * u.rad

            lat = np.deg2rad(ephem[self.body]["HAE"]["latitude"][id_epoch])
            self.lat_hae = np.interp(
                times.jd, epoch_time.jd, lat, left=np.nan, right=np.nan
            )
            self.lat_hae = self.lat_hae * u.rad

            r = ephem[self.body]["CARR"]["radius"][id_epoch]
            self.r_c = np.interp(times.jd, epoch_time.jd, r, left=np.nan, right=np.nan)
            self.r_c = (self.r_c * u.km).to(u.solRad)

            lon = np.deg2rad(ephem[self.body]["CARR"]["longitude"][id_epoch])
            lon = np.unwrap(lon)
            self.lon_c = np.interp(
                times.jd, epoch_time.jd, lon, left=np.nan, right=np.nan
            )
            self.lon_c = zerototwopi(self.lon_c)
            self.lon_c = self.lon_c * u.rad

            lat = np.deg2rad(ephem[self.body]["CARR"]["latitude"][id_epoch])
            self.lat_c = np.interp(
                times.jd, epoch_time.jd, lat, left=np.nan, right=np.nan
            )
            self.lat_c = self.lat_c * u.rad

        ephem.close()


class ConeCME:
    """
    A class containing the parameters of a cone model cme.
    Attributes:
        t_launch: Time of Cone CME launch, in seconds after the start of the simulation.
        longitude: HEEQ Longitude of the CME launch direction, in radians.
        v: CME nose speed in km/s.
        width: Angular width of the CME, in radians.
        initial_height: Initiation height of the CME, in km. Defaults to HUXt inner boundary at
                       30 solar radii.
        radius: Initial radius of the CME, in km.
        thickness: Thickness of the CME cone, in km.
        coords: Dictionary containing the radial and longitudinal (for HUXT2D) coordinates of the
                of Cone CME for each model time step.
    """

    # Some decorators for checking the units of input arguments
    @u.quantity_input(t_launch=seconds)
    @u.quantity_input(longitude=deg)
    @u.quantity_input(latitude=deg)
    @u.quantity_input(v=km_per_s)
    @u.quantity_input(width=deg)
    @u.quantity_input(thickness=solRad)
    @u.quantity_input(fixed_duration=seconds)
    def __init__(
        self,
        t_launch=0.0 * seconds,
        longitude=0.0 * deg,
        latitude=0.0 * deg,
        v=1000.0 * km_per_s,
        width=30.0 * deg,
        thickness=0.0 * solRad,
        initial_height=30 * solRad,
        cme_expansion=False,
        cme_fixed_duration=True,
        fixed_duration=8.5 * 60 * 60 * seconds,
        label=None,
    ):
        """
        Set up a Cone CME with specified parameters.
        Args:
            t_launch: Time of Cone CME launch, in seconds after the start of the simulation.
            longitude: HEEQ Longitude of the CME launch direction, in radians.
            latitude: HEEQ latitude of the CME launch direction, in radians.
            v: CME nose speed in km/s.
            width: Angular width of the CME, in degrees.
            thickness: Thickness of the CME cone, in solar radii.
            initial_height: Height (in solRad) that corresponds to the launch time.
            cme_expansion : Whether to insert a declining speed profile at the inner boundary
            cme_fixed_duration : Whether to fix the CME duration, or do a standard cone CME
            fixed_duration : If fixed duration, the value to use
        Returns:
            None
        """

        self.t_launch = (
            t_launch  # Time of CME launch, after the start of the simulation
        )
        lon = zerototwopi(longitude.to(rad).value) * rad
        self.longitude = lon  # User-supplied Longitudinal launch direction of the CME
        self.latitude = latitude.to(rad)  # Latitude launch direction of the CME
        self.v = v  # CME nose speed
        self.width = width  # Angular width
        self.initial_height = (
            initial_height  # (should match the inner boundary of HUXt)
        )
        self.radius = self.initial_height * np.tan(
            self.width / 2.0
        )  # Initial radius of CME
        self.thickness = thickness  # Extra CME thickness
        self.coords = {}
        self.frame = "NA"
        self.longitude_huxt = (
            -1 * rad
        )  # the HUXt longitude, adjusted for sidereal if necessary
        self.cme_expansion = cme_expansion
        self.cme_fixed_duration = cme_fixed_duration
        self.fixed_duration = fixed_duration
        if isinstance(label, str) | (label is None):
            self.label = label
        else:
            raise ValueError(
                f"Label must be an instance of str or None, not {type(label)}"
            )

        self.__version__ = get_version()

    def parameter_array(self):
        """
        Returns a numpy array of CME parameters. This is used in the numba optimised solvers that
        don't play nicely with classes.
        Returns:
            None
        """
        cme_parameters = [
            self.t_launch.to("s").value,
            self.longitude_huxt.to("rad").value,
            self.latitude.to("rad").value,
            self.width.to("rad").value,
            self.v.value,
            self.initial_height.to("km").value,
            self.radius.to("km").value,
            self.thickness.to("km").value,
            self.longitude.to("rad").value,
            self.cme_expansion,
            self.cme_fixed_duration,
            self.fixed_duration.to("s").value,
        ]
        return cme_parameters

    def _track_(self, model, cme_id):
        """
        Tracks the perimeter of each ConeCME through the solution in the HUXt model instance.
        Updates the ConeCME.coords dictionary of CME coordinates.
        Args:
            model: A HUXt instance with a solution containing ConeCMEs
            cme_id: ID number of the CME to link the ConeCME object with the CME tracer fields.
        Returns:
             None
        """
        # Keep track of synodic or sidereal
        self.frame = copy.copy(model.frame)

        # Pull out the particle field for this CME
        cme_r_field = model.cme_particles_r[cme_id, :, :, :]
        cme_v_field = model.cme_particles_v[cme_id, :, :, :]

        # Setup dictionary to track this CME
        self.coords = {
            j: {
                "time": empty_array,
                "model_time": empty_array * seconds,
                "front_id": empty_array * u.dimensionless_unscaled,
                "lon": empty_array * model.lon.unit,
                "r": empty_array * model.r.unit,
                "lat": empty_array * model.latitude.unit,
                "v": empty_array * model.v_grid.unit,
            }
            for j in range(model.nt_out)
        }

        # Loop through timesteps, save out coords to coords dict
        for j, t in enumerate(model.time_out):
            self.coords[j]["model_time"] = t
            self.coords[j]["time"] = model.time_init + t

            cme_r_front = cme_r_field[j, 0, :]
            cme_r_back = cme_r_field[j, 1, :]

            cme_v_front = cme_v_field[j, 0, :]
            cme_v_back = cme_v_field[j, 1, :]

            if np.any(np.isfinite(cme_r_front)) | np.any(np.isfinite(cme_r_back)):
                # Get longitudes and center on CME
                lon = model.lon - self.longitude

                # single longitude runs need different treatment to multi lon runs.
                if lon.size == 1:
                    if lon > np.pi * rad:
                        lon -= 2 * np.pi * rad
                    elif lon < -np.pi * rad:
                        lon += 2 * np.pi * rad

                    lons = np.hstack([lon, lon])
                    cme_r = np.hstack([cme_r_front, cme_r_back])
                    cme_v = np.hstack([cme_v_front, cme_v_back])
                    front_id = np.hstack([1.0, 0.0])
                else:
                    # Correct the wrap arounds at +/-pi
                    lon[lon > np.pi * rad] -= 2 * np.pi * rad
                    lon[lon < -np.pi * rad] += 2 * np.pi * rad

                    # Find indices that sort the longitudes, to make a wraparound of lons
                    id_sort_inc = np.argsort(lon)
                    id_sort_dec = np.flipud(id_sort_inc)

                    cme_r_front = cme_r_front[id_sort_inc]
                    cme_r_back = cme_r_back[id_sort_dec]

                    cme_v_front = cme_v_front[id_sort_inc]
                    cme_v_back = cme_v_back[id_sort_dec]

                    lon_front = lon[id_sort_inc]
                    lon_back = lon[id_sort_dec]

                    # Only keep good values
                    id_good = np.isfinite(cme_r_front)
                    cme_r_front = cme_r_front[id_good]
                    cme_v_front = cme_v_front[id_good]
                    lon_front = lon_front[id_good]

                    id_good = np.isfinite(cme_r_back)
                    cme_r_back = cme_r_back[id_good]
                    cme_v_back = cme_v_back[id_good]
                    lon_back = lon_back[id_good]

                    # Get one array of longitudes and radii from the front and back particles
                    lons = np.hstack([lon_front, lon_back])
                    cme_r = np.hstack([cme_r_front, cme_r_back])
                    cme_v = np.hstack([cme_v_front, cme_v_back])
                    front_id = np.hstack(
                        [np.ones(cme_r_front.shape), np.zeros(cme_r_back.shape)]
                    )

                # Save to dict
                self.coords[j]["r"] = (cme_r * km).to(solRad)
                self.coords[j]["v"] = cme_v * km_per_s
                self.coords[j]["lon"] = lons + self.longitude
                self.coords[j]["front_id"] = front_id * u.dimensionless_unscaled
                self.coords[j]["lat"] = model.latitude.copy()

    def compute_arrival_at_body(self, body_name):
        """
        Compute the arrival of the CME at a solar system body. Available bodies are those
        accepted by the observer class, Mercury, Venus, Earth, STA, and STB. Takes account of
        differences between synodic and sidereal frames
        Args:
            body_name: String body name as accepted by the Observer class, including Mercury, Venus,
             Earth, STA, and STB.
        Returns:
             arrival_stats: A dictionary of the arrival stats of the CME, with keys hit, hit_id,
                            t_arrive, t_transit, lon, r, and v.
        """

        # Get body ephemeris
        times = Time([coord["time"] for i, coord in self.coords.items()])
        body = Observer(body_name, times)
        arrival_stats = self.compute_arrival_at_location(body.lon, body.r)

        return arrival_stats

    def compute_arrival_at_location(self, longitude, radius):
        """
        Compute the arrival of the CME at a location specified with a longitude and radius. Takes
        account of differences between synodic and sidereal frames.
        Args:
            longitude: location longitude at t=0 of the model run. It should be in radians and be
                       a scalar or have the same size as time.
            radius: location radius at t=0 of the model run.It should be in radians and be
                       a scalar or have the same size as time.
        Returns:
             arrival_stats: A dictionary of the arrival statistics of the CME, with keys hit,
                            hit_id, t_arrive, t_transit, lon, r, and v.
        """
        if not isinstance(longitude, u.Quantity):
            raise TypeError("longitude must be Quantity")

        if not isinstance(radius, u.Quantity):
            raise TypeError("radius must be Quantity")

        # Get body ephemeris
        times = Time([coord["time"] for i, coord in self.coords.items()])

        is_scalar = np.ndim(longitude) & np.ndim(
            radius
        )  # np.iscalar doesnt work on quantities
        if not is_scalar:
            # If not scalar, must have coords for each time step.
            match_len = (longitude.size == radius.size) & (longitude.size == times.size)
            if not match_len:
                raise ValueError(
                    "longitude and radius must be single values or be arrays of "
                    "length equal to the number of time steps"
                )

        if is_scalar == 1:
            arrive_rad = np.ones(times.size) * radius
            arrive_lon = np.ones(times.size) * longitude

        # Correct longitudes if in sidereal frame
        if self.frame == "sidereal":
            earth = Observer("EARTH", times)
            delta_lon = earth.lon_hae - earth.lon_hae[0]
            arrive_lon = zerototwopi(longitude + delta_lon)
            arrive_lon = arrive_lon * earth.lon.unit

        # Center longitudes on CME nose, between -180:180
        arrive_lon = arrive_lon - self.longitude
        id_low = arrive_lon < -180 * deg
        id_high = arrive_lon > 180 * deg
        if np.any(id_low):
            arrive_lon[id_low] += 360 * deg
        elif np.any(id_high):
            arrive_lon[id_high] -= 360 * deg

        hit = False
        t_front = []
        r_front = []
        v_front = []
        # Loop through coords at each timestep
        for i, coord in self.coords.items():
            if len(coord["r"]) == 0:
                continue

            # Get lon and radial coords of the CME front only.
            r_cme = coord["r"]
            v_cme = coord["v"]
            lon_cme = coord["lon"]
            front_id = coord["front_id"] == 1.0
            r_cme = r_cme[front_id]
            v_cme = v_cme[front_id]
            lon_cme = lon_cme[front_id] - self.longitude

            # If there are any CME front coords, then work out pos.
            if np.any(front_id):
                # Handle case for HUXt run on multiple longitudes first
                if len(lon_cme) > 1:
                    # Look up the cme front radial coord along body longitude
                    r_interp = np.interp(
                        arrive_lon[i], lon_cme, r_cme, left=np.nan, right=np.nan
                    )
                    v_interp = np.interp(
                        arrive_lon[i], lon_cme, v_cme, left=np.nan, right=np.nan
                    )
                    if np.isfinite(r_interp):
                        t_front.append(coord["time"].jd)
                        r_front.append(r_interp)
                        v_front.append(v_interp.value)
                    else:
                        continue

                elif len(lon_cme) == 1:
                    # HUXt run on a single longitude, so don't interpolate front to body lon
                    # Instead, check when cme lon within tolerance lon of body

                    # If body and cme are within 1.5 deg of each other, assume they hit.
                    if np.isclose(arrive_lon[i], lon_cme, atol=1.5 * deg):
                        t_front.append(coord["time"].jd)
                        r_front.append(r_cme[0])
                        v_front.append(v_cme[0].value)
                    else:
                        continue

                # Has CME front crossed body radius
                if r_front[-1] > arrive_rad[i]:
                    hit = True
                    hit_id = i
                    hit_lon = arrive_lon[i] + self.longitude
                    hit_lon = zerototwopi(hit_lon) * rad
                    hit_rad = arrive_rad[i]

                    # Interpolate the arrival time and transit time
                    # from radial coords before and after body radius
                    t_arrive = np.interp(arrive_rad[i], r_front, t_front)
                    t_transit = (t_arrive - t_front[0]) * day
                    t_arrive = Time(t_arrive, format="jd")

                    v_arrive = np.interp(arrive_rad[i], r_front, v_front)
                    hit_v = v_arrive * km_per_s
                    break

        if not hit:
            hit_id = False
            t_arrive = Time("0000-01-01T00:00:00")
            t_transit = np.nan * day
            hit_lon = np.nan * deg
            hit_rad = np.nan * solRad
            hit_v = np.nan * km_per_s

        arrival_stats = {
            "hit": hit,
            "hit_id": hit_id,
            "t_arrive": t_arrive,
            "t_transit": t_transit,
            "lon": hit_lon,
            "r": hit_rad,
            "v": hit_v,
        }

        return arrival_stats


class HUXt:
    """
    A class containing the HUXt model described in Owens et al. (2020,
    DOI:10.1007/s11207-020-01605-3)

    Users must specify the solar wind speed boundary condition through the v_boundary keyword
    argument. Failure to do so defaults to a 400 km/s boundary.

    Model coordinate system is HEEQ radius and longitude.

    Attributes:
        cmes: A list of ConeCME instances used in the model solution.
        cr_num: If provided, this gives the Carrington rotation number of the selected period,
                else 9999.
        cr_lon_init: The initial Carrington longitude of Earth at the models initial timestep
                     (2 pi at the start of the CR, 0 at the end).
        daysec: seconds in a day.
        dlon: Longitudinal grid spacing (in radians)
        dr: Radial grid spacing (in km).
        dt: Model time step (in seconds), set by the CFL condition with v_max and dr.
        dt_out: Output model time step (in seconds).
        dt_scale: Integer scaling number to set the model output time step relative to the models
                  CFL time step.
        dtdr: Ratio of the model time step and radial grid step (in seconds/km).
        frame : either synodic or sidereal
        kms: An astropy unit instance of km/s.
        lon: Array of model longtidues (in radians).
        model_time: time in seconds from the model start time. Includes spin up
        nlon: Number of longitudinal grid points.
        nr: Number of radial grid points.
        Nt: Total number of model time steps, including spin up.
        nt_out: Number of output model time steps.
        r_accel: Scale parameter determining the residual solar wind acceleration.
        r: Radial grid (in km).
        r_grid: Array of radial coordinates meshed with the longitudinal coordinates (in km).
        rrel: Radial grid relative to 30rS (in km).
        rotation_period:  rotation period (in seconds), either synodic or sidereal
        simtime: Simulation time (in seconds).
        time: Array of model time steps, including spin up (in seconds).
        time_init: The UTC time corresponding to the initial Carrington rotation number and
                   longitude. Else, NaN.
        time_out: Array of output model time steps (in seconds).
        twopi: two pi radians
        v_boundary: Inner boundary solar wind speed profile (in km/s).
        v_max: Maximum model speed in km/s, used with the CFL condition to set the model time step.
        v_grid: Array of model speed including ConeCMEs for each time, radius, and longitude,
                in km/s.
    """

    # Decorators to check units on input arguments
    @u.quantity_input(v_boundary=km_per_s)
    @u.quantity_input(simtime=day)
    @u.quantity_input(cr_lon_init=deg)
    def __init__(
        self,
        v_boundary=np.nan * km_per_s,
        b_boundary=np.nan,
        cr_num=np.nan,
        cr_lon_init=360.0 * deg,
        latitude=0 * deg,
        r_min=30 * solRad,
        r_max=240 * solRad,
        lon_out=np.nan * rad,
        lon_start=np.nan * rad,
        lon_stop=np.nan * rad,
        simtime=5.0 * day,
        dt_scale=1.0,
        frame="synodic",
        input_v_ts=np.nan * km_per_s,
        input_b_ts=np.nan,
        input_iscme_ts=np.nan,
        input_t_ts=np.nan * seconds,
        track_cmes=True,
        spinup=True,
    ):
        """
        Initialise the HUXt model instance.

            v_boundary: Inner solar wind speed boundary condition. An array of size nlon
                        (default 128). Units of km/s.
            b_boundary: Inner B polarity boundary condition. An array of size nlon (default 128).
                        Units of km/s.
            cr_num: Integer Carrington rotation number. Used to determine the planetary and
                    spacecraft positions
            cr_lon_init: Carrington longitude of Earth at model initialisation, in degrees.
            latitude: Helio latitude (from the equator) of HUXt plane, in degrees
            lon_out: A specific single longitude (relative to Earth) to compute HUXt solution along,
                     in degrees
            lon_start: The first longitude (in a clockwise sense) of the longitude range to solve
                       HUXt over.
            lon_stop: The last longitude (in a clockwise sense) of the longitude range to solve
                      HUXt over.
            r_min: The radial inner boundary distance of HUXt.
            r_max: The radial outer boundary distance of HUXt.
            simtime: Duration of the simulation window, in days.
            dt_scale: Integer scaling number to set the model output time step relative to the
                      models CFL time.
            frame: string determining the rotation frame for the model
            input_v_ts: Time series of inner boundary V conditions. For initialising HUXt with,
                        for example, in-situ observations from L1. If used as a keyword argument,
                        this overrides v_boundary input.
            input_bv_ts: Time series of inner boundary B conditions. For initialising HUXt with,
                         for example, in-situ observations from L1. If used as a keyword argument,
                         overrides b_boundary input.
            input_t_ts: Times of input_v_ts in seconds, including spin up.
            input_iscme_ts: Boolean mask time series indicating what time steps correspond to CMEs
                            in input_v_ts. If used as a keyword argument, overrides ConeCMEs past to
                            huxt.sovle().
            save_full_v: Boolean flag to determine if the full v field (including spin up) is
                         saved for post-processing.
            track_cmes: Boolean flag to determine if CMEs are tracked at run time, which costs a
                        small reduction in computational speed reduction.
            spinup: If True (default), run a spin-up period before t = 0 so the solar wind fills
                    the domain. Set False to start at t = 0 with no spin-up, which is only
                    meaningful with an initial state from set_initial_state(); otherwise the
                    domain starts from a uniform 400 km/s.
        """

        # some constants and units
        constants = huxt_constants()
        self.twopi = constants["twopi"]
        self.daysec = constants["daysec"]
        self.kms = constants["kms"]
        self.alpha = constants["alpha"]  # Scale parameter for residual SW acceleration
        self.r_accel = constants[
            "r_accel"
        ]  # Spatial scale parameter for residual SW acceleration
        self.__version__ = get_version()

        # Set the frame of reference. Synodic keeps ES line at 0 degrees longitude.
        # sidereal means Earth moves to increasing longitude with time
        assert frame in ["synodic", "sidereal"]
        self.frame = frame
        if frame == "synodic":
            self.rotation_period = constants[
                "synodic_period"
            ]  # Solar Synodic period from Earth.
        elif frame == "sidereal":
            self.rotation_period = constants["sidereal_period"]

        self.v_max = constants["v_max"]
        self.nlong = constants["nlong"]
        del constants

        # Extract paths of figure and data directories
        dirs = _setup_dirs_()
        self._boundary_dir_ = dirs["boundary_conditions"]
        self._data_dir_ = dirs["HUXt_data"]
        self._figure_dir_ = dirs["HUXt_figures"]
        self._ephemeris_file = dirs["ephemeris"]

        # Set up radial coordinates - in solar radius
        self.r, self.dr, self.rrel, self.nr = radial_grid(r_min=r_min, r_max=r_max)

        # Set up longitude coordinates - in radians.
        self.lon, self.dlon, self.nlon = longitude_grid(
            lon_out=lon_out, lon_start=lon_start, lon_stop=lon_stop
        )

        if (self.frame == "sidereal") & (self.nlon == 1):
            print(
                "Warning: HUXt configured for a 1-D run in the sidereal frame. This simulation "
                "will not work correctly with functions like "
                "huxt_analysis.get_observer_time_series()"
            )

        # Set up the latitude
        self.latitude = latitude.to(rad)

        # Set up the time grid. The spin-up (buffer) period is long enough for the slowest
        # expected solar wind to cross the radial grid.
        self.dt_scale = dt_scale * u.dimensionless_unscaled
        if spinup:
            buffertime = 1.05 * (self.rrel[-1] / huxt_constants()["v_min"]).to(u.day)
        else:
            buffertime = 0 * u.day

        self._set_time_grid(simtime=simtime, buffertime=buffertime)

        # Establish the Carrington (time stationary) speed boundary condition
        if np.all(np.isnan(v_boundary)):
            print("Warning: No V boundary conditions supplied. Using default")
            self.v_boundary = 400 * np.ones(self.nlong) * self.kms
            lon_boundary, dlon, _ = longitude_grid()
            self.v_boundary_lons = lon_boundary * rad
        elif not np.all(np.isnan(v_boundary)):
            # check that the implicit time step from vlong is not comparable to the HUXt timestep
            assert v_boundary.size < 4600  # this equates to about 9 mins

            self.v_boundary = v_boundary
            # generate the long grid for this v profile
            nv = len(v_boundary)
            dlon = 2 * np.pi / nv
            self.v_boundary_lons = (
                np.arange(dlon / 2, 2 * np.pi - dlon / 2 + dlon / 10, dlon) * rad
            )

        # Keep a protected version that isn't processed for use in saving/loading model runs
        self._v_boundary_init_ = self.v_boundary.copy()

        self.track_b = False
        if np.all(np.isnan(b_boundary)):
            self.b_boundary = np.ones(len(self.v_boundary_lons))
            self.b_boundary_lons = self.v_boundary_lons
        elif not np.all(np.isnan(b_boundary)):
            # check that the implicit time step from vlong is not comparable to the HUXt timestep
            assert b_boundary.size < 4600  # this equates to about 9 mins

            self.b_boundary = b_boundary
            self.track_b = True
            # Keep a protected version that isn't processed for use in saving/loading model runs
            self._b_boundary_init_ = self.b_boundary.copy()
            # generate the long grid for this b profile
            nb = len(b_boundary)
            dlon = 2 * np.pi / nb
            self.b_boundary_lons = (
                np.arange(dlon / 2, 2 * np.pi - dlon / 2 + dlon / 10, dlon) * rad
            )

        # add a flag for tracking streaklines
        self.track_streak = False

        # Determine the CR number used for spacecraft/planetary positions.
        if np.isnan(cr_num):
            print(
                "No initiation time specified. Defaulting to start of CR2000, 20/2/2003"
            )
            self.cr_num = 2000 * u.dimensionless_unscaled
            cr_lon_init = 0 * rad
        else:
            self.cr_num = cr_num * u.dimensionless_unscaled

        # Check cr_lon_init, make sure in 0-2 pi range.
        self.cr_lon_init = cr_lon_init.to("rad")
        if (self.cr_lon_init < 0.0 * rad) | (self.cr_lon_init > self.twopi * rad):
            print(
                f"Warning: cr_lon_init={self.cr_lon_init}, outside expected range. "
                f"Rectifying to 0-2pi."
            )
            self.cr_lon_init = zerototwopi(self.cr_lon_init.value) * rad

            # Compute model UTC initalisation time
        cr_frac = self.cr_num.value + (
            (self.twopi - self.cr_lon_init.value) / self.twopi
        )
        self.time_init = sun.carrington_rotation_time(cr_frac)

        # Rotate the boundary condition as required by cr_lon_init.
        lon_shifted = zerototwopi((self.v_boundary_lons - self.cr_lon_init).value)
        id_sort = np.argsort(lon_shifted)
        lon_shifted = lon_shifted[id_sort]
        v_b_shifted = self.v_boundary[id_sort]
        self.v_boundary = np.interp(
            self.v_boundary_lons.value, lon_shifted, v_b_shifted, period=self.twopi
        )

        lon_shifted = zerototwopi((self.b_boundary_lons - self.cr_lon_init).value)
        id_sort = np.argsort(lon_shifted)
        lon_shifted = lon_shifted[id_sort]
        b_b_shifted = self.b_boundary[id_sort]
        self.b_boundary = np.interp(
            self.b_boundary_lons.value, lon_shifted, b_b_shifted, period=self.twopi
        )

        # Preallocate space for the output for the solar wind fields
        self.v_grid = np.zeros((self.nt_out, self.nr, self.nlon)) * self.kms
        if self.track_b:
            self.b_grid = np.zeros((self.nt_out, self.nr, self.nlon))

        # Mesh the spatial coordinates.
        self.lon_grid, self.r_grid = np.meshgrid(self.lon, self.r)

        # Empty list for storing ConeCME objects
        self.cmes = []

        self.track_cmes = track_cmes

        # Numpy array of model parameters for parsing to external functions that use numba
        self.model_params = np.array(
            [
                self.dtdr.value,
                self.alpha.value,
                self.r_accel.value,
                self.dt_scale.value,
                self.nt_out,
                self.nr,
                self.nlon,
                self.r[0].to("km").value,
                self.rotation_period.to(seconds).value,
            ]
        )

        # Process inputs for time-dependent boundary conditions, e.g. from in-situ data
        self.input_b_ts = np.nan
        self.input_b_ts_flag = False
        self.input_iscme_ts = np.nan
        self.input_iscme_ts_flag = False
        self.input_v_ts = np.nan * km_per_s
        self.input_v_ts_flag = False
        if not np.all(np.isnan(input_v_ts)):
            # find the required longitudes
            full_lon_grid, dlon, _ = longitude_grid()
            _, _, y_ind = np.intersect1d(
                self.lon.value, full_lon_grid.value, return_indices=True
            )

            self.input_v_ts = input_v_ts[:, y_ind]
            self.model_time = input_t_ts
            self.buffertime = np.maximum(-input_t_ts[0], 0 * u.s)
            self.input_v_ts_flag = True

            # B polarity
            if not np.all(np.isnan(input_b_ts)):
                self.input_b_ts = input_b_ts[:, y_ind]
                self.input_b_ts_flag = True
                self.track_b = True

            # CME flag boundary
            if not np.all(np.isnan(input_iscme_ts)):
                self.input_iscme_ts = input_iscme_ts[:, y_ind]
                self.input_iscme_ts_flag = True

        self._check_spinup()

    def _check_spinup(self):
        """
        Warn if the spin-up is too short for the slowest inner-boundary wind to cross the radial
        grid, in which case the start of the run still contains the initial conditions.
        Returns:
            None
        """
        if self.buffertime <= 0 * u.s:
            return
        v_slowest = self.v_boundary.min()
        if self.input_v_ts_flag:
            v_slowest = min(v_slowest, np.nanmin(self.input_v_ts))
        spinup_needed = 1.05 * (self.rrel[-1] / v_slowest).to(u.s)
        if self.buffertime + self.dt < spinup_needed:
            warnings.warn(
                f"The slowest inner-boundary speed ({v_slowest.to_value(self.kms):.0f} km/s) needs "
                f"a spin-up of {spinup_needed.to_value(u.day):.1f} days to cross the model "
                f"domain, but the spin-up is {self.buffertime.to_value(u.day):.1f} days. The "
                "start of the run may still reflect the initial conditions.",
                stacklevel=3,
            )

    def _set_time_grid(self, simtime=None, buffertime=None):
        """
        Set the simulation length and spin-up period, and rebuild the model and output time steps.

        Change simtime or buffertime through this method rather than by assigning the attributes
        so that the time steps stay consistent with them.
        Args:
            simtime: Duration of the simulation. Unchanged if None.
            buffertime: Duration of the spin-up period before t = 0. Unchanged if None. Rounded
                        down to a whole number of model time steps.
        Returns:
            None
        """
        if simtime is not None:
            self.simtime = simtime.to(u.s)
        if buffertime is None:
            buffertime = self.buffertime

        grid = time_grid(
            self.simtime,
            self.dt_scale,
            dr=self.dr,
            v_max=self.v_max,
            buffertime=buffertime,
        )

        self.dt = grid["dt"]
        self.dtdr = grid["dtdr"]
        self.buffertime = grid["buffertime"]
        self.model_time = grid["model_time"]
        self.dt_out = grid["dt_out"]
        self.nt_out = grid["nt_out"]
        self.time_out = grid["time_out"]

    def ts_from_vlong(self):
        """
        Generate the input ambient time series from the v_boundary (lon) values
        Returns:
            None
        """

        model_time = self.model_time
        buffertime = self.buffertime
        dlondt = self.twopi * self.dt / self.rotation_period
        _, _, nlon = longitude_grid()
        self.model_time = model_time

        # How many radians of Carrington rotation in this simulation length
        simlon = self.twopi * self.simtime / self.rotation_period
        # How many radians of Carrington rotation are in the spin-up period?
        bufferlon = self.twopi * buffertime / self.rotation_period

        # Variables to store the input conditions.
        self.input_v_ts = np.nan * np.ones((model_time.size, nlon))
        if self.track_b:
            self.input_b_ts = np.nan * np.ones((model_time.size, nlon))

        # Loop through model longitudes and compute boundary conditions at each radial profile.
        for i in range(self.lon.size):
            if self.lon.size == 1:
                lon_out = self.lon.value
            else:
                lon_out = self.lon[i].value

            # Find the Carrigton longitude range spanned by the spin up and simulation period,
            # centered on simulation longitude
            lon_start = lon_out - simlon - dlondt
            lon_stop = lon_out + bufferlon

            # IMPROVED: Use linspace instead of arange to guarantee exact size match
            num_points = model_time.size
            lonint = np.linspace(lon_start, lon_stop, num_points, endpoint=False)

            # Size verification check (can be removed after testing)
            assert lonint.size == model_time.size, (
                f"Size mismatch: lonint ({lonint.size}) != model_time ({model_time.size})"
            )

            # Rectify so that it is between 0-2 pi
            loninit = zerototwopi(lonint)
            # Interpolate the inner boundary speed to this higher resolution
            vinit = np.interp(
                loninit,
                self.v_boundary_lons.value,
                self.v_boundary.value,
                period=2 * np.pi,
            )
            # convert from cr longitude to timesolve
            vinput = np.flipud(vinit)

            # Additional safety check
            if vinput.size != self.input_v_ts.shape[0]:
                raise ValueError(
                    f"vinput size ({vinput.size}) does not match "
                    f"input_v_ts rows ({self.input_v_ts.shape[0]})"
                )

            # Store the input series
            self.input_v_ts[:, i] = vinput

            if self.track_b:
                binit = np.interp(
                    loninit,
                    self.b_boundary_lons.value,
                    self.b_boundary,
                    period=2 * np.pi,
                )
                # convert from cr longitude to timesolve
                binput = np.flipud(binit)

                # Additional safety check for b field
                if binput.size != self.input_b_ts.shape[0]:
                    raise ValueError(
                        f"binput size ({binput.size}) does not match "
                        f"input_b_ts rows ({self.input_b_ts.shape[0]})"
                    )

                # Store the input series
                self.input_b_ts[:, i] = binput

    def process_longitude(self, i, n_cme, n_hcs_max, streak_times):
        """
        Process a single longitude slice in the HUXt simulation.
        This helper function is used for parallel execution across longitudes.

        Args:
            i: Longitude index to process
            n_cme: Number of CMEs
            n_hcs_max: Maximum number of HCS particles
            streak_times: Streakline timing data

        Returns:
            Tuple of (i, v, cme_r_bounds, cme_v_bounds, hcs_r, streak_r)
        """
        # check if there is b polarity data
        if self.track_b:
            bslice = self.input_b_ts[:, i]
        else:
            bslice = self.input_v_ts[:, i] * np.nan

        # actually run the HUXt solver
        v, cme_r_bounds, cme_v_bounds, hcs_r, streak_r = solve_radial(
            self.input_v_ts[:, i],
            bslice,
            self.input_iscme_ts[:, i],
            self.model_time,
            self.rrel.value,
            self.model_params,
            n_cme,
            n_hcs_max,
            streak_times[i, :, :, :],
        )

        return i, v, cme_r_bounds, cme_v_bounds, hcs_r, streak_r

    @u.quantity_input(streak_carr=rad)
    def solve(self, cme_list, streak_carr=empty_array * rad, save=False, tag=""):
        """
        Solve HUXt for the provided longitudinal boundary conditions and cme list. Updates the
        HUXt.v_grid
        Args:
            cme_list: A list of ConeCME instances to use in solving HUXt
            streak_carr: An numpy array of Carrington longitudes from which to trace streaklines,
                         units of radians.
            save: Boolean, if True saves model output to HDF5 file
            tag: String, appended to the filename of the saved solution.
        Returns:
            None
        """

        # ======================================================================
        # Generate ambient solar wind time series
        # ======================================================================
        # If the input time series has not been prescribed,
        # Generate it from v(long)
        if not self.input_v_ts_flag:
            self.ts_from_vlong()

        # ======================================================================
        # Process CME list
        # ======================================================================
        # Make a copy of the CME list objects so that the originals are not modified
        input_cme_list = copy.deepcopy(cme_list)

        # Quality-control the CME list. Check:
        # Only ConeCMEs in the list
        # Make sidereal correction if necessary
        # Check launch time is not in the spin up period before simulation time.
        cme_list_checked = []
        for cme in input_cme_list:
            if isinstance(cme, ConeCME):
                if self.frame == "sidereal":
                    # if the solution is in the sideral frame, adjust CME longitudes
                    earthpos = self.get_observer("EARTH")
                    # time and longitude from start of run
                    dt_t0 = (earthpos.time - self.time_init).to(seconds)
                    dlon_t0 = earthpos.lon_hae - earthpos.lon_hae[0]
                    # find the CME hae longitude relative to the run start
                    cme_hae = np.interp(
                        cme.t_launch.to(seconds).value, dt_t0.value, dlon_t0
                    )
                    # adjust the CME HEEQ longitude accordingly
                    cme.longitude_huxt = zerototwopi(cme.longitude + cme_hae) * rad
                else:
                    cme.longitude_huxt = cme.longitude

                if cme.t_launch >= 0 * seconds:
                    # add the CME to the list
                    cme_list_checked.append(cme)
                else:
                    print(
                        f"Warning: ConeCME had negative t_launch ({cme.t_launch}), which is not"
                        f" allowed."
                    )
                    print(
                        "Warning: This ConeCME object was not passed into the HUXt solver"
                    )
            else:
                print(
                    "Warning: cme_list contained objects other than ConeCME instances.  These "
                    "were excluded"
                )

        self.cmes = cme_list_checked

        # If CMEs parsed, get an array of their parameters for using with the solver
        if len(self.cmes) > 0:
            cme_params = [cme.parameter_array() for cme in self.cmes]
            cme_params = np.array(cme_params)
            # Sort the CMEs in launch order.
            id_sort = np.argsort(cme_params[:, 0])
            cme_params = cme_params[id_sort]
            # Also sort the list of ConeCMEs so that it corresponds ot cme_params
            self.cmes = [self.cmes[i] for i in id_sort]
        else:
            # create dummy cme
            dummy_cme = ConeCME()
            cme_params = np.nan * np.zeros((1, len(dummy_cme.parameter_array())))

        # sanity check the CME initial height is the same as the model inner boundary
        if len(self.cmes) > 0:
            for cme in self.cmes:
                assert self.r[0] == cme.initial_height

        # check CME speeds aren't so fast they will butt up against the CFL condition.
        if len(self.cmes) > 0:
            constants = huxt_constants()
            v_max = constants["v_max"]
            for cme in self.cmes:
                if cme.v >= v_max:
                    raise ValueError(
                        f"CME speed {cme.v} is larger than allowed for CFL limit  of"
                        f" {v_max}"
                    )
                if cme.v >= 0.8 * v_max:
                    print(
                        f"Warning: CME speed of {cme.v} is close to CFL limit of {v_max}. "
                        f"Simulation may be unstable"
                    )

        # ======================================================================
        # Add CMEs
        # ======================================================================
        # See if the cmes-flag input time series has been prescribed
        if self.input_iscme_ts_flag:
            # CME input has been parsed as input - set up some dummy coneCME's
            # to hold the CME tracking data
            n_cme = np.nanmax(self.input_iscme_ts)
            # Create a dummy CME list to sort the boundaries
            self.cmes = []
            for _ in range(n_cme):
                cme = ConeCME(
                    t_launch=0 * seconds,
                    longitude=0 * deg,
                    width=0 * deg,
                    v=0 * self.kms,
                    thickness=0 * solRad,
                )
                self.cmes.append(cme)
        else:
            # CME input has not been specified, but ConeCME's may have been input
            # So configure input_iscme_ts from the ConeCMES.
            self.input_iscme_ts = 0 * np.ones(
                (self.model_time.size, self.nlon), dtype="int"
            )

            n_cme = len(self.cmes)
            if n_cme > 0:
                # Loop through model longitudes and add the CMEs
                for i in range(self.lon.size):
                    if self.lon.size == 1:
                        lon_out = self.lon.value
                    else:
                        lon_out = self.lon[i].value

                    # Add the CMEs to the input series
                    v, isincme = add_cmes_to_input_series(
                        self.input_v_ts[:, i],
                        self.model_time,
                        lon_out,
                        self.r[0].to("km").value,
                        cme_params,
                        self.latitude.value,
                    )

                    self.input_v_ts[:, i] = v
                    self.input_iscme_ts[:, i] = isincme

        # Set up the CME test particle position field
        self.cme_particles_r = (
            np.zeros((n_cme, self.nt_out, 2, self.nlon)) * u.dimensionless_unscaled
        )
        self.cme_particles_v = (
            np.zeros((n_cme, self.nt_out, 2, self.nlon)) * u.dimensionless_unscaled
        )

        # ======================================================================
        # Set up the HCS test particle position field
        # ======================================================================
        n_hcs_max = 0
        if self.track_b:
            # convert Br to polarity
            self.input_b_ts = np.sign(self.input_b_ts)

            # find the number of HCS crossings at long
            n_hcs = np.zeros(self.lon.size)
            for i in range(self.lon.size):
                db = self.input_b_ts[:-1, i] - self.input_b_ts[1:, i]
                n_hcs[i] = (abs(db) > 0.01).sum()

            # create variables to store the HCS positions
            n_hcs_max = int(max(n_hcs)) + 1
            self.hcs_particles_r = (
                np.zeros((n_hcs_max, self.nt_out, 2, self.nlon))
                * u.dimensionless_unscaled
            )

        # ======================================================================
        # Set up the streak lines
        # ======================================================================
        if isinstance(streak_carr, u.Quantity) & (streak_carr.size > 0):
            self.track_streak = True
            self.streak_lon_r0 = np.ones((len(self.time_out), len(streak_carr)))

            # compute the number of intersections with each longitude
            time_from_start = self.model_time - self.model_time[0]
            nrot = int(np.ceil(time_from_start[-1] / self.rotation_period) + 1)

            streak_times = np.ones((self.nlon, len(streak_carr), nrot, 2)) * np.nan
            # work out the source longitude at the start of spin up
            for istreak, carr in enumerate(streak_carr):
                # convert from Carrington longitude to model lon at t=0
                lon_src = zerototwopi(carr - self.cr_lon_init) * rad

                # adjust the source longitude for the spin-up time
                dl_spinup = (
                    2 * np.pi * self.buffertime.to(seconds) / self.rotation_period
                )
                lon_0 = zerototwopi(lon_src.to(rad).value - dl_spinup)

                # compute the model longitude of the streak line footpoint with time
                streak_lon_t = (
                    lon_0 + time_from_start * 2 * np.pi / self.rotation_period
                ) * rad

                # save the streakline footpoint longitude on the model time step
                self.streak_lon_r0[:, istreak] = np.interp(
                    self.time_out, self.model_time, streak_lon_t, period=2 * np.pi
                )

                for ilon, lon in enumerate(self.lon):
                    for irot in range(nrot):
                        # find the time index of the streakline at the given lon
                        id_in = np.argmin(
                            abs(
                                streak_lon_t
                                - (lon - self.dlon / 2 + 2 * np.pi * irot * rad)
                            )
                        )
                        id_out = np.argmin(
                            abs(
                                streak_lon_t
                                - (lon + self.dlon / 2 + 2 * np.pi * irot * rad)
                            )
                        )

                        # if id_out ==0, then the streakline hasn't made it to that lon
                        if 0 < id_in < len(time_from_start) - 1:
                            streak_times[ilon, istreak, irot, 0] = id_in
                            streak_times[ilon, istreak, irot, 1] = id_out

            # self.streak_times = streak_times
            self.streak_particles_r = (
                np.zeros((self.nt_out, len(streak_carr), nrot, self.nlon))
                * np.nan
                * u.dimensionless_unscaled
            )

        else:
            streak_times = np.ones((self.nlon, 1, 1, 1)) * np.nan

        # ======================================================================
        # Solve the time series at each longitude
        # ======================================================================
        for i in range(self.lon.size):
            i, v, cme_r_bounds, cme_v_bounds, hcs_r, streak_r = self.process_longitude(
                i, n_cme, n_hcs_max, streak_times
            )

            # Save the output at each longitude
            self.v_grid[:, :, i] = v * self.kms
            self.cme_particles_r[:, :, :, i] = cme_r_bounds * u.dimensionless_unscaled
            self.cme_particles_v[:, :, :, i] = cme_v_bounds * u.dimensionless_unscaled
            if self.track_b:
                self.hcs_particles_r[:, :, :, i] = hcs_r * u.dimensionless_unscaled
            if self.track_streak:
                self.streak_particles_r[:, :, :, i] = (
                    streak_r * u.dimensionless_unscaled
                )

        # Update CMEs positions by tracking through the solution.
        if self.track_cmes:
            updated_cmes = []
            for cme_num, cme in enumerate(self.cmes):
                cme._track_(self, cme_num)
                updated_cmes.append(cme)

            self.cmes = updated_cmes

        # Create the bgrid
        if self.track_b:
            if self.nlon == 1:
                lons = np.array([self.lon.value])
            else:
                lons = self.lon.value

            self.b_grid = bgrid_from_hcs(
                self.hcs_particles_r,
                self.input_b_ts,
                self.model_time.value,
                self.time_out.value,
                self.r.to(km).value,
                lons,
            )

        if save:
            if tag == "":
                print("Warning, blank tag means file likely to be overwritten")
            self.save(tag=tag)

    def save(self, tag=""):
        """
        Save all model fields output to a HDF5 file.
        Args:
            tag: identifying string to append to the filename
        Returns:
             out_filepath: Full path to the saved file.
        """
        # Open up hdf5 data file for the HI flow stats
        filename = f"HUXt_CR{np.int32(self.cr_num.value):03d}_{tag}.hdf5"
        out_filepath = os.path.join(self._data_dir_, filename)

        if os.path.isfile(out_filepath):
            # File exists, so delete and start new.
            print(f"Warning: {out_filepath} already exists. Overwriting")
            os.remove(out_filepath)

        out_file = h5py.File(out_filepath, "w")

        # Save the Cone CME parameters to a new group.
        allcmes = out_file.create_group("ConeCMEs")
        for i, cme in enumerate(self.cmes):
            cme_name = f"ConeCME_{i:02d}"
            cmegrp = allcmes.create_group(cme_name)
            for k, v in cme.__dict__.items():
                if k == "frame":
                    cmegrp.create_dataset(k, data=v)

                if k == "label":
                    if isinstance(v, str):
                        cmegrp.create_dataset(k, data=v)
                    else:
                        cmegrp.create_dataset(k, data="None")

                if k not in ["coords", "frame", "label"]:
                    # check if the CME property has a value (new BOOLs do not)
                    if hasattr(v, "value"):
                        dset = cmegrp.create_dataset(k, data=v.value)
                        dset.attrs["unit"] = v.unit.to_string()
                    else:
                        dset = cmegrp.create_dataset(k, data=v)
                        dset.attrs["unit"] = "None"

                out_file.flush()
                # Now handle the dictionary of CME boundary coordinates coords > time_out > position
                if k == "coords":
                    coordgrp = cmegrp.create_group(k)
                    for time, position in v.items():
                        time_label = f"t_out_{time:03d}"
                        timegrp = coordgrp.create_group(time_label)
                        for pos_label, pos_data in position.items():
                            if pos_label == "time":
                                timegrp.create_dataset(pos_label, data=pos_data.isot)
                            else:
                                dset = timegrp.create_dataset(
                                    pos_label, data=pos_data.value
                                )
                                dset.attrs["unit"] = pos_data.unit.to_string()

                            out_file.flush()

        # Loop over the attributes of the model instance and save select keys/attributes.
        keys = [
            "cr_num",
            "cr_lon_init",
            "simtime",
            "dt",
            "v_max",
            "r_accel",
            "alpha",
            "dt_scale",
            "time_out",
            "dt_out",
            "r",
            "dr",
            "lon",
            "dlon",
            "r_grid",
            "lon_grid",
            "v_grid",
            "latitude",
            "v_boundary",
            "_v_boundary_init_",
            "cme_particles_r",
            "cme_particles_v",
            "streak_particles_r",
            "streak_lon_r0",
            "hcs_particles_r",
            "frame",
            "track_cmes",
            "track_b",
            "track_streak",
        ]

        # Handle keys to magnetic field arrays seperately
        mag_keys = ["_b_boundary_init_", "b_boundary_lons", "b_boundary", "b_grid"]

        for k, v in self.__dict__.items():
            if k in keys:
                if isinstance(v, str):
                    dset = out_file.create_dataset(k, data=v)
                elif isinstance(v, u.Quantity):
                    dset = out_file.create_dataset(k, data=v.value)
                    dset.attrs["unit"] = v.unit.to_string()
                elif isinstance(v, np.ndarray):
                    dset = out_file.create_dataset(k, data=v)
                    dset.attrs["unit"] = u.dimensionless_unscaled.to_string()
                elif isinstance(v, bool):
                    dset = out_file.create_dataset(k, data=int(v))
                    dset.attrs["unit"] = "bool"

                # Add on the dimensions of the spatial grids
                if k in ["r_grid", "lon_grid"]:
                    dset.dims[0].label = "radius"
                    dset.dims[1].label = "longitude"

                # Add on the dimensions of the output speed fields.
                if k == "v_grid":
                    dset.dims[0].label = "time"
                    dset.dims[1].label = "radius"
                    dset.dims[2].label = "longitude"

                out_file.flush()

            # Only save the magnetic field arrays if they exist.
            if self.track_b and k in mag_keys:

                if isinstance(v, np.ndarray):
                    dset = out_file.create_dataset(k, data=v)
                    dset.attrs["unit"] = u.dimensionless_unscaled.to_string()
                elif isinstance(v, u.Quantity):
                    dset = out_file.create_dataset(k, data=v.value)
                    dset.attrs["unit"] = v.unit.to_string()

                if k == "b_grid":
                    dset.dims[0].label = "time"
                    dset.dims[1].label = "radius"
                    dset.dims[2].label = "longitude"

                out_file.flush()

        out_file.close()
        return out_filepath

    def get_observer(self, body):
        """
        Returns an instance of the Observer class, giving the HEEQ and Carrington coordinates at
        each model timestep. This is only well-defined if the model was initialised with a
        Carrington rotation number.
        Args:
            body: String specifying which body to look up.
        Returns:
            obs: An Observer instance for body at times from HUXt.time_init + HUXt.time_out
        """
        times = self.time_init + self.time_out
        obs = Observer(body, times)
        return obs


class HUXt3d:
    """
    A class containing a list of HUXt classes, to enable multiple latitudes to be simulated,
    plotted, animated, etc. together

    Attributes inherited from HUXt. Additional:
        lat: The list of latitudes of individual HUXt runs, in radians from the equator
        nlat: The number of latitudes simulated
        HUXtlat: List of individual HUXt model classes at each latitude
        v_in: a list of Carrington longitude solar wind profiles at each simulated latitude
        br_in: a list of Carrington longitude Br profiles at each simulated latitude


    """

    # Decorators to check units on input arguments
    @u.quantity_input(v_map=km_per_s)
    @u.quantity_input(v_map_lat=rad)
    @u.quantity_input(v_map_long=rad)
    @u.quantity_input(latitude_max=deg)
    @u.quantity_input(latitude_min=deg)
    @u.quantity_input(simtime=day)
    @u.quantity_input(cr_lon_init=deg)
    def __init__(
        self,
        v_map=np.nan * km_per_s,
        v_map_lat=np.nan * rad,
        v_map_long=np.nan * rad,
        cr_num=np.nan,
        cr_lon_init=360.0 * deg,
        latitude_max=30 * deg,
        latitude_min=-30 * deg,
        r_min=30 * solRad,
        r_max=240 * solRad,
        lon_out=np.nan * rad,
        lon_start=np.nan * rad,
        lon_stop=np.nan * rad,
        simtime=5.0 * day,
        dt_scale=1.0,
    ):
        """
        Initialise the HUXt3D instance.

            v_map: Inner solar wind speed boundary Carrington map. Must have units of km/s.
            v_map_lat: List of latitude positions for v_map, in radians
            v_map_long: List of Carrington longitudes for v_map, in radians
            br_map: Inner Br boundary Carrington map. Must have no units.
            br_map_lat: List of latitude positions for br_map, in radians
            br_map_long: List of Carrington longitudes for br_map, in radians
            latitude_max: Maximum helio latitude (from the equator) of HUXt plane, in degrees
            latitude_min: Maximum helio latitude (from the equator) of HUXt plane, in degrees
            cr_num: Integer Carrington rotation number. Used to determine the planetary and
                    spacecraft positions
            cr_lon_init: Carrington longitude of Earth at model initialisation, in degrees.
            lon_out: A specific single longitude (relative to Earth) to compute HUXt solution along,
                     in degrees
            lon_start: The first longitude (in a clockwise sense) of the longitude range to solve
                       HUXt over.
            lon_stop: The last longitude (in a clockwise sense) of the longitude range to solve
                      HUXt over.
            r_min: The radial inner boundary distance of HUXt.
            r_max: The radial outer boundary distance of HUXt.
            simtime: Duration of the simulation window, in days.
            dt_scale: Integer scaling number to set the model output time step relative to the
                      models CFL time.
            cme_expansion: Boolean, whether CMEs have a declining velocity profile at the inner
                           boundary
        """

        # Define latitude grid
        self.latitude_min = latitude_min.to(rad)
        self.latitude_max = latitude_max.to(rad)
        self.lat, self.nlat = latitude_grid(self.latitude_min, self.latitude_max)

        assert len(v_map_lat) == len(v_map[:, 1])
        assert len(v_map_long) == len(v_map[1, :])

        # Get the HUXt longitudinal grid
        longs, _, _ = longitude_grid(lon_start=0.0 * rad, lon_stop=2 * np.pi * rad)

        # Extract the vr value at the given latitudes
        self.v_in = []
        vlong = np.ones(len(v_map_long))
        for thislat in self.lat:
            for ilong in range(len(v_map_long)):
                vlong[ilong] = np.interp(
                    thislat.value, v_map_lat.value, v_map[:, ilong].value
                )

            # Interpolate this longitudinal profile to the HUXt resolution
            self.v_in.append(np.interp(longs.value, v_map_long.value, vlong) * km_per_s)

        # Set up the model at each latitude
        self.HUXtlat = []
        for i in range(self.nlat):
            self.HUXtlat.append(
                HUXt(
                    v_boundary=self.v_in[i],
                    latitude=self.lat[i],
                    cr_num=cr_num,
                    cr_lon_init=cr_lon_init,
                    r_min=r_min,
                    r_max=r_max,
                    lon_out=lon_out,
                    lon_start=lon_start,
                    lon_stop=lon_stop,
                    simtime=simtime,
                    dt_scale=dt_scale,
                )
            )

    def solve(self, cme_list):
        """
        Compute solution of HUXt3d instance.
        Args:
            cme_list: A list of ConeCME objects to solve
        Returns:
            None
        """
        for model in self.HUXtlat:
            model.solve(cme_list)


def huxt_constants():
    """
    Function to generate a dictionary of useful constants.
    Returns:
        constants: A dictionary of constants that configure HUXt
    """
    nlong = 128  # Number of longitude bins for a full longitude grid [128]
    dr = (
        1.5 * solRad
    )  # Radial grid step. With v_max, this sets the model time step [1.5 Rs]
    nlat = 45  # Number of latitude bins for a full latitude grid [45]
    v_max = (
        3000 * km_per_s
    )  # Maximum expected solar wind speed. Sets timestep [3000 km/s]
    v_min = 250 * (
        u.km / u.s
    )  # Minimum expected solar wind speed. Sets spin-up length [250 km/s]

    # CONSTANTS - DON'T CHANGE
    twopi = 2.0 * np.pi
    daysec = 24 * 60 * 60 * seconds
    kms = km_per_s
    alpha = (
        0.15 * u.dimensionless_unscaled
    )  # Scale parameter for residual SW acceleration
    r_accel = 50 * solRad  # Spatial scale parameter for residual SW acceleration
    synodic_period = 27.2753 * daysec  # Solar Synodic rotation period from Earth.
    sidereal_period = 25.38 * daysec  # Solar sidereal rotation period

    constants = {
        "twopi": twopi,
        "daysec": daysec,
        "kms": kms,
        "alpha": alpha,
        "r_accel": r_accel,
        "synodic_period": synodic_period,
        "sidereal_period": sidereal_period,
        "v_max": v_max,
        "v_min": v_min,
        "dr": dr,
        "nlong": nlong,
        "nlat": nlat,
    }

    return constants


@u.quantity_input(r_min=solRad)
@u.quantity_input(r_max=solRad)
def radial_grid(r_min=30.0 * solRad, r_max=240.0 * solRad):
    """
    Define the radial grid of the HUXt model. Step size is fixed, but inner and outer boundary
    may be specified.
    Args:
        r_min: The heliocentric distance of the inner radial boundary.
        r_max: The heliocentric distance of the outer radial boundary.
    Returns:
        r: An array of radial coordinates, relative to the Sun's center, in solar radii.
        dr: The radial grid step value, in solar radii.
        rrel: An array of radial coordinates, relative to the model inner boundary.
        nr: The number of radial grid steps.
    """
    if r_min >= r_max:
        print(
            "Warning, r_min cannot be less than r_max. Defaulting to r_min=30rs and r_max=240rs"
        )
        r_min = 30 * solRad
        r_max = 240 * solRad

    if r_min < 2.0 * solRad:
        print("Warning, r_min should not be less than 5.0rs. Defaulting to 5.0rs")
        r_min = 5.0 * solRad

    if r_max > 3000 * solRad:
        print("Warning, r_max should not be more than 400rs. Defaulting to 400rs")
        r_max = 400 * solRad

    constants = huxt_constants()
    dr = constants["dr"]
    r = np.arange(r_min.value, r_max.value + dr.value, dr.value)
    r = r * dr.unit
    nr = r.size
    # acceleration is scaled relative to 30rS
    rrel = r - 30 * solRad
    return r, dr, rrel, nr


@u.quantity_input(lon_out=rad)
@u.quantity_input(lon_start=rad)
@u.quantity_input(lon_stop=rad)
def longitude_grid(lon_out=np.nan * rad, lon_start=np.nan * rad, lon_stop=np.nan * rad):
    """
    Define the longitude grid of the HUXt model.
    Args:
        lon_out: A single output longitude.
        lon_start: The first longitude (in a clockwise sense) of a longitude range, in radians.
        lon_stop: The last longitude (in a clockwise sense) of a longitude range, in radians.
    Returns:
        lon: An array of longitude values, or single longitude value, in radians.
        dlon: Spacing of the (regular) longitude grid.
        nlon: Number of longitude values returned.
    """
    # Check the inputs.
    twopi = 2.0 * np.pi
    single_longitude = False
    longitude_range = False
    if np.isfinite(lon_out):
        # Select single longitude only. Check in range
        if (lon_out < 0 * rad) | (lon_out > twopi * rad):
            lon_out = zerototwopi(lon_out.to("rad").value)
            lon_out = lon_out * rad

        single_longitude = True
    elif np.isfinite(lon_start) & np.isfinite(lon_stop):
        # Select a range of longitudes. Check limits in range.
        if (lon_start < 0 * rad) | (lon_start > twopi * rad):
            lon_start = zerototwopi(lon_start.to("rad").value)
            lon_start = lon_start * rad

        if (lon_stop < 0 * rad) | (lon_stop > twopi * rad):
            lon_stop = zerototwopi(lon_stop.to("rad").value)
            lon_stop = lon_stop * rad

        longitude_range = True

    # Form the full longitude grid.
    nlon = huxt_constants()["nlong"]
    dlon = twopi / nlon
    lon_min_full = dlon / 2.0
    lon_max_full = twopi - (dlon / 2.0)
    lon, dlon = np.linspace(lon_min_full, lon_max_full, nlon, retstep=True)
    lon = lon * rad
    dlon = dlon * rad

    # Now get only the selected longitude or range of longitudes
    if single_longitude:
        # Lon_out takes precedence over lon_min and lon_max
        id_match = np.argmin(np.abs(lon - lon_out))
        lon = lon[id_match]
        nlon = lon.size

    elif longitude_range:
        # How to do the logic of this?
        # Want clockwise between lon start and lon stop
        if lon_start < lon_stop:
            id_match = (lon >= lon_start) & (lon <= lon_stop)
        elif lon_start > lon_stop:
            id_match = (lon >= lon_start) | (lon <= lon_stop)

        lon = lon[id_match]
        nlon = lon.size

    return lon, dlon, nlon


@u.quantity_input(latitude_min=rad)
@u.quantity_input(latitude_max=rad)
def latitude_grid(latitude_min=np.nan, latitude_max=np.nan):
    """
    Define the latitude grid of the HUXt model. This is constant in sine latitude
    Args:
        latitude_min: The maximum latitude above the equator, in radians
        latitude_max: The minimum latitude below the equator, in radians
    Returns:
        lat: Array of latitude positions between given limits, in radians
        nlat: Number of latitude positions between given limits
    """
    # Check the inputs.
    assert latitude_max > latitude_min
    assert np.absolute(latitude_max) <= (np.pi / 2) * rad
    assert np.absolute(latitude_min) <= (np.pi / 2) * rad

    # Form the full longitude grid.
    nlat = huxt_constants()["nlat"]

    dsinlat = 2 / nlat
    sinlat_min_full = -1 + dsinlat / 2.0
    sinlat_max_full = 1 - dsinlat / 2.0
    sinlat, dsinlat = np.linspace(sinlat_min_full, sinlat_max_full, nlat, retstep=True)
    lat = np.arcsin(sinlat) * rad

    # Now get only the selected range of latitudes
    id_match = (lat >= latitude_min) & (lat <= latitude_max)
    lat = lat[id_match]
    nlat = lat.size

    return lat, nlat


def time_grid(simtime, dt_scale, dr=None, v_max=None, buffertime=0 * u.s):
    """
    Define the model time step, the model time steps including spin-up, and the output time steps.

    Model time steps are whole multiples of dt, so t = 0 falls exactly on a step. Building them
    with np.arange(-buffertime, ...) accumulates rounding error, which left the t = 0 step slightly
    negative or positive depending on the run configuration and so shifted the output by one step.
    Args:
        simtime: The length of the simulation.
        dt_scale: An integer specifying how frequently model time steps are saved to output.
        dr: Radial grid spacing. Uses the SURF default if omitted.
        v_max: Maximum speed for the CFL condition. Uses the SURF default if omitted.
        buffertime: Length of the spin-up period before t = 0. Rounded down to a whole number of
                    model time steps.
    Returns:
        time_grid_dict: A dictionary of the model time step (dt, dtdr), the spin-up period rounded
                        to whole steps (buffertime), the model time steps from the start of spin-up
                        to the end of the simulation (model_time), and the output time step, count
                        and times (dt_out, nt_out, time_out).
    """
    constants = huxt_constants()
    if v_max is None:
        v_max = constants["v_max"]
    if dr is None:
        dr = constants["dr"]
    if v_max <= 0 * (u.km / u.s):
        raise ValueError("v_max must be positive")
    if dr <= 0 * u.solRad:
        raise ValueError("dr must be positive")
    dr = dr.to("km")
    dt = (dr / v_max).to("s")
    dtdr = dt / dr

    # Model time steps, from the start of spin-up to the end of the simulation
    n_buffer = int(np.trunc((buffertime / dt).decompose().value))
    n_sim = int(np.ceil((simtime / dt).decompose().value))
    model_time = np.arange(-n_buffer, n_sim + 1) * dt

    nt = np.int32(
        np.floor(simtime.to(dt.unit) / dt)
    )  # number of time steps in the simulation
    dt_out = dt_scale * dt  # time step of the output
    nt_out = np.int32(nt / dt_scale)  # number of time steps in the output
    time_out = np.arange(0, nt_out) * dt_out  # Output time steps

    time_grid_dict = {
        "dt": dt,
        "dtdr": dtdr,
        "buffertime": n_buffer * dt,
        "model_time": model_time,
        "dt_out": dt_out,
        "nt_out": nt_out,
        "time_out": time_out,
    }
    return time_grid_dict


def _setup_dirs_():
    """
    Function to pull out the directories of boundary conditions, ephemeris, and to save figures and
    output data.
    Returns:
        dirs: A dictionary of paths to HUXt directories of code, data, figures, and relevant files.
    """

    # Get path of huxt.py
    cwd = os.path.abspath(os.path.dirname(__file__))

    dirs = {
        "ephemeris": os.path.join(cwd, "data", "ephemeris", "ephemeris.hdf5"),
        "example_inputs": os.path.join(cwd, "data", "example_inputs"),
    }

    bc_dir = Path(
        user_data_dir(appname="huxt", appauthor=False), "data", "boundary_conditions"
    )
    bc_dir.mkdir(parents=True, exist_ok=True)
    dirs["boundary_conditions"] = str(bc_dir)

    sim_dir = Path(user_data_dir(appname="huxt", appauthor=False), "data", "huxt")
    sim_dir.mkdir(parents=True, exist_ok=True)
    dirs["HUXt_data"] = str(sim_dir)

    fig_dir = Path(user_data_dir(appname="huxt", appauthor=False), "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    dirs["HUXt_figures"] = str(fig_dir)

    # Just check the directories exist.
    for key, val in dirs.items():
        if key == "ephemeris":
            if not os.path.isfile(val):
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), val)
        else:
            if not os.path.isdir(val):
                raise NotADirectoryError(errno.ENOENT, os.strerror(errno.ENOENT), val)

    return dirs


@jit(nopython=True)
def zerototwopi(angles):
    """
    Function to constrain angles to the 0-2 pi domain.
    Args:
        angles: a numpy array of angles.
    Returns:
        angles_out: a numpy array of angles constrained to 0-2 pi domain.
    """

    twopi = 2.0 * np.pi
    angles_out = angles
    a = -np.floor_divide(angles_out, twopi)
    angles_out = angles_out + (a * twopi)

    return angles_out


@jit(nopython=True, nogil=True)
def solve_radial(
    vinput, binput, iscmeinput, model_time, rrel, params, n_cme, n_hcs_max, streak_times
):
    """
    Solve the radial profile as a function of time (including spinup), and return radial profile
    at specified output timesteps.
    Tracks CME frotns as test particles
    Args:
        vinput: Timeseries of inner boundary solar wind speeds.
        binput: Timeseries of inner boundary radial magnetic field.
        iscmeinput: Timeseries of in/out of a CME at the inner boundary.
        model_time: Array of model timesteps.
        rrel: Array of model radial coordinates relative to 30rS.
        params: Array of HUXt parameters.
        n_cme: Number of CMEs in the whole model run (not nec this longitude).
        n_hcs_max: Maximum number of HCS crossings at any longitude
        streak_times: time indices of streak foot points to track
    Returns:
        v_grid: Array of radial solar wind speed profile as a function of time.
        cme_particles_r: Array of CME tracer particle positions as a function of time.
        cme_particles_v: Array of CME tracer particle speeds as a function of time.
    """

    # unpack the HUXt params
    dtdr = params[0]
    alpha = params[1]
    r_accel = params[2]
    dt_scale = np.int32(params[3])
    nt_out = np.int32(params[4])
    nr = np.int32(params[5])
    r_boundary = params[7]
    # Compute the radial grid for the test particles
    rgrid = (
        rrel - rrel[0]
    ) * 695700.0 + r_boundary  # Can't use astropy.units because numba
    dr = rgrid[1] - rgrid[0]
    dt = dtdr * dr

    # Preallocate space for solutions
    v_grid = np.zeros((nt_out, nr))
    cme_particles_r = np.zeros((n_cme, nt_out, 2)) * np.nan
    cme_particles_v = np.zeros((n_cme, nt_out, 2)) * np.nan

    # Check if CMEs need to be tracked.
    do_cme = 0
    if np.any(iscmeinput) > 0:
        do_cme = 1

    # Check if HCS needs to be tracked.
    hcs_particles = np.zeros((n_hcs_max, nt_out, 2)) * np.nan

    # see if there are any streaklines to be traced
    do_streak = False
    if not (np.isnan(streak_times)).all():
        do_streak = True
        n_streaks = len(streak_times[:, 0, 0])
        n_rots = len(streak_times[0, :, 0])

        streak_particles = np.ones((nt_out, n_streaks, n_rots)) * np.nan
        r_streakparticles = np.ones((n_streaks, n_rots)) * np.nan
    else:
        streak_particles = np.ones((1, 1, 1)) * np.nan

    iter_count = 0
    t_out = 0
    hcs_count = 0

    for t, time in enumerate(model_time):
        # Get the initial condition, which will update in the loop,
        # and snapshots saved to output at the right steps.
        if t == 0:
            v = np.ones(nr) * 400
            r_cmeparticles = np.ones((n_cme, 2)) * np.nan
            v_cmeparticles = np.ones((n_cme, 2)) * np.nan
            r_hcsparticles = np.ones((n_hcs_max, 2)) * np.nan

        # Update the inner boundary conditions
        v[0] = vinput[t]

        # see if there's an HCS crossing to be inserted at the boundary
        if t > 0:
            if binput[t] - binput[t - 1] > 0:
                r_hcsparticles[hcs_count, 0] = r_boundary
                r_hcsparticles[hcs_count, 1] = 1
                hcs_count = hcs_count + 1
            elif binput[t] - binput[t - 1] < 0:
                r_hcsparticles[hcs_count, 0] = r_boundary
                r_hcsparticles[hcs_count, 1] = -1
                hcs_count = hcs_count + 1

        # see if there's a new streakline to track and if so, insert at boundary
        if do_streak:
            for istreak in range(n_streaks):
                for irot in range(n_rots):
                    if t == streak_times[istreak, irot, 0]:
                        # add a particle in
                        r_streakparticles[istreak, irot] = r_boundary

        # Compute the boundary speed of each CME at this time.
        if time > 0 and do_cme == 1:

            for n in range(n_cme):
                # Check if this point is within the cone CME
                if iscmeinput[t] > 0:
                    thiscme = iscmeinput[t] - 1

                    # If the leading-edge test particle doesn't exist, add it
                    if np.isnan(r_cmeparticles[thiscme, 0]):
                        r_cmeparticles[thiscme, 0] = r_boundary
                        v_cmeparticles[thiscme, 0] = v[0]

                    # Hold the CME trailing-edge test particle at the inner boundary
                    # Until if condition breaks
                    r_cmeparticles[thiscme, 1] = r_boundary
                    v_cmeparticles[thiscme, 1] = v[0]

        # Update all fields for the given longitude
        u_up = v[1:].copy()
        u_dn = v[:-1].copy()

        # Do a single model time step
        u_up_next = _upwind_step_(u_up, u_dn, dtdr, alpha, r_accel, rrel)

        # Save the updated time step
        v[1:] = u_up_next.copy()

        # Move the CME test particles forward
        if t > 0 and do_cme:
            for n in range(n_cme):  # loop over each CME
                for bound in range(2):  # loop over front and rear boundaries
                    if not np.isnan(r_cmeparticles[n, bound]):
                        # Linearly interpolate the speed
                        v_test = np.interp(r_cmeparticles[n, bound] - dr / 2, rgrid, v)

                        # Advance the test particle
                        r_cmeparticles[n, bound] = (
                            r_cmeparticles[n, bound] + v_test * dt
                        )
                        v_cmeparticles[n, bound] = v_test


                # If the leading edge is past the outer boundary, put it at the outer boundary
                r_cmeparticles[n, 0] = min(r_cmeparticles[n, 0], rgrid[-1])

                # If the trailing edge is past the outer boundary, delete
                if r_cmeparticles[n, 1] > rgrid[-1]:
                    r_cmeparticles[n, :] = rgrid[-1]

        # Move the HCS test particles forward
        if t > 0:
            for n in range(n_hcs_max):  # loop over each HCS
                if not np.isnan(r_hcsparticles[n, 0]):
                    # Linearly interpolate the speed
                    v_test = np.interp(r_hcsparticles[n, 0] - dr / 2, rgrid, v)

                    # Advance the test particle
                    r_hcsparticles[n, 0] = r_hcsparticles[n, 0] + v_test * dt

                if r_hcsparticles[n, 0] > rgrid[-1]:
                    # If the leading edge is past the outer boundary, delete
                    r_hcsparticles[n, 0] = np.nan

        # move the streak line particles forward
        if t > 0 and do_streak:
            for istreak in range(n_streaks):
                for irot in range(n_rots):
                    if not np.isnan(r_streakparticles[istreak, irot]):
                        # Linearly interpolate the speed
                        v_test = np.interp(
                            r_streakparticles[istreak, irot] - dr / 2, rgrid, v
                        )

                        # Advance the test particle
                        r_streakparticles[istreak, irot] = (
                            r_streakparticles[istreak, irot] + v_test * dt
                        )

                    if r_streakparticles[istreak, irot] > rgrid[-1]:
                        # If the leading edge is past the outer boundary, delete
                        r_streakparticles[istreak, irot] = np.nan

        # Save this frame to output if it is an output time step
        if time >= 0:
            iter_count = iter_count + 1
            if iter_count == dt_scale and t_out <= nt_out - 1:
                v_grid[t_out, :] = v.copy()
                cme_particles_r[:, t_out, :] = r_cmeparticles.copy()
                cme_particles_v[:, t_out, :] = v_cmeparticles.copy()
                hcs_particles[:, t_out, :] = r_hcsparticles.copy()
                if do_streak:
                    streak_particles[t_out, :, :] = r_streakparticles.copy()
                t_out = t_out + 1
                iter_count = 0

    return v_grid, cme_particles_r, cme_particles_v, hcs_particles, streak_particles


@jit(nopython=True)
def add_cmes_to_input_series(vinput, model_time, lon, r_boundary, cme_params, latitude):
    """
    Add CMEs to the model input time series
    Args:
        vinput: Timeseries of inner boundary solar wind speeds
        model_time: Array of model timesteps
        lon: The longitude of this radial
        r_boundary: The HUXt inner boundary in rS
        cme_params: Array of ConeCME parameters to include in the solution. One row for each CME,
                    with columns as required by _is_in_cone_cme_boundary_expanding_
        latitude: Latitude (from the equator) of the HUXt plane
    Returns:
        v: vinput with CME speeds added
        isincme: Boolean time series of CME occurrence at inner boundary
    """

    n_cme = cme_params.shape[0]
    v = vinput
    isincme = v * 0

    for t, time in enumerate(model_time):
        # Compute the boundary speed of each CME at this time.
        # Set the boundary to the maximum CME speed at this time.
        if time > 0:
            v_update_cme = np.zeros(n_cme) * np.nan
            for n in range(n_cme):
                cme = cme_params[n, :]
                cme_expansion = cme[9]
                # Check if this point is within the cone CME
                iscme, dist_from_nose = _is_in_cme_boundary_(
                    r_boundary, lon, latitude, time, cme
                )
                if iscme:
                    if cme_expansion:
                        # use Owens2005 empirical relations
                        v_update_cme[n] = (
                            cme[4] * (1 - dist_from_nose) + 200 * dist_from_nose
                        )
                    else:
                        v_update_cme[n] = cme[4]

                    # record the CME number
                    isincme[t] = n + 1

            # See if there are any CMEs
            if not np.all(np.isnan(v_update_cme)):
                v[t] = np.nanmax(v_update_cme)

    return v, isincme


@jit(nopython=True)
def _upwind_step_(v_up, v_dn, dtdr, alpha, r_accel, rrel):
    """
    Compute the next step in the upwind scheme of Burgers equation with added acceleration of the
    solar wind.
    Args:
        v_up: A numpy array of the upwind radial values. Units of km/s.
        v_dn: A numpy array of the downwind radial values. Units of km/s.
        dtdr: Ratio of HUXts time step and radial grid step. Units of s/km.
        alpha: Scale parameter for residual Solar wind acceleration.
        r_accel: Spatial scale parameter of residual solar wind acceleration. Units of km.
        rrel: The model radial grid relative to the radial inner boundary coordinate. Units of km.
    Returns:
         v_up_next: The upwind values at the next time step, numpy array with units of km/s.
    """

    # Arguments for computing the acceleration factor
    accel_arg = -rrel[:-1] / r_accel
    accel_arg_p = -rrel[1:] / r_accel

    # Get an estimate of the next time step
    v_up_next = v_up - dtdr * v_up * (v_up - v_dn)
    # Compute the probable speed at 30rS from the observed speed at r
    v_source = v_dn / (1.0 + alpha * (1.0 - np.exp(accel_arg)))
    # Then compute the speed gain between r and r+dr
    v_diff = alpha * v_source * (np.exp(accel_arg) - np.exp(accel_arg_p))
    # Add the residual acceleration over this grid cell
    v_up_next = v_up_next + (v_dn * dtdr * v_diff)

    return v_up_next


@jit(nopython=True)
def _is_in_cme_boundary_(r_boundary, lon, lat, time, cme_params):
    """
    Check whether a given lat, lon point on the inner boundary is within a given CME.
    Returns the fraction of the distance between nose and tail, which can be used to
    produce a declining speed profile mimicking expansion
    Args:
        r_boundary: Height of model inner boundary.
        lon: A HEEQ latitude, in radians.
        lat: A HEEQ longitude, in radians.
        time: Model time step, in seconds
        cme_params: An array containing the cme parameters
    Returns:
         isincme: Boolean, True if coordinate is on or inside the CME domain.
         dist_from_nose: Float, fractional distance from nose to tail.
    """

    cme_t_launch = cme_params[0]
    cme_lon = cme_params[1]
    cme_lat = cme_params[2]
    cme_v = cme_params[4]
    cme_radius = cme_params[6]  # the physical width at the inner boundary
    cme_thickness = cme_params[7]
    cme_fixed_duration = cme_params[10]
    fixed_duration = cme_params[11]

    # change the cme speed so that it produces the correct pulse duration
    if cme_fixed_duration:
        cme_v = (cme_radius * 2 + cme_thickness) / fixed_duration

    isincme = False
    dist_from_nose = 0.0

    # Compute y, the height of CME nose above the surface
    y = cme_v * (time - cme_t_launch)

    # compute x, the radius of the cme currently threading the inner boundary
    if (y >= 0) & (y < cme_radius):
        # this is the front hemisphere of the spherical CME
        # compute x, the distance of the current longitude from the nose
        x = np.sqrt(y * (2 * cme_radius - y))
    elif (y >= (cme_radius + cme_thickness)) & (y <= (2 * cme_radius + cme_thickness)):
        # this is the back hemisphere of the spherical CME
        y = y - cme_thickness
        x = np.sqrt(y * (2 * cme_radius - y))
    elif (cme_thickness > 0) & (y >= cme_radius) & (y <= (cme_radius + cme_thickness)):
        # this is the "mass" between the hemispheres
        x = cme_radius
    else:
        # the CME is not threading the inner boundary
        return False, dist_from_nose

    # convert x back to an angular width
    ang_width = np.arctan(x / r_boundary)

    # compute the angle between the given point and the CME centre
    delta_long = lon - cme_lon
    # Calculate the central angle between the reference point and the cme centroid
    # using the spherical law of cosines
    central_angle = np.arccos(
        np.sin(lat) * np.sin(cme_lat)
        + np.cos(lat) * np.cos(cme_lat) * np.cos(delta_long)
    )

    if central_angle <= ang_width:
        isincme = True
        # also compute the fractional distance from nose to tail
        r_of_nose = cme_v * (time - cme_t_launch)
        nose_to_tail_r = 2 * cme_radius + cme_thickness
        dist_from_nose = r_of_nose / nose_to_tail_r

    return isincme, dist_from_nose


def load_HUXt_run(filepath):
    """
    Load in data from a saved HUXt run. If Br fields are not saved, pads with
    NaN to avoid conflicts with other HUXt routines.
    Args:
        filepath: The full path to a HDF5 file containing the output from HUXt.save()
    Returns:
        cme_list: A list of instances of ConeCME
        model: An instance of HUXt containing loaded results.
    """
    if os.path.isfile(filepath):
        data = h5py.File(filepath, "r")

        cr_num = np.int32(data["cr_num"])
        cr_lon_init = data["cr_lon_init"][()] * u.Unit(
            data["cr_lon_init"].attrs["unit"]
        )
        simtime = data["simtime"][()] * u.Unit(data["simtime"].attrs["unit"])
        simtime = simtime.to(day)
        dt_scale = data["dt_scale"][()]
        v_boundary = data["_v_boundary_init_"][()] * u.Unit(
            data["_v_boundary_init_"].attrs["unit"]
        )
        r = data["r"][()] * u.Unit(data["r"].attrs["unit"])
        lon = data["lon"][()] * u.Unit(data["lon"].attrs["unit"])
        lat = data["latitude"][()] * u.Unit(data["latitude"].attrs["unit"])
        nlon = lon.size
        frame = data["frame"][()].decode("utf-8")
        track_cmes = bool(data["track_cmes"][()])
        track_b = bool(data["track_b"][()])
        track_streak = bool(data["track_streak"][()])

        if track_b:
            b_boundary = data["_b_boundary_init_"][()]
            b_boundary_lons = data["b_boundary_lons"][()] * u.Unit(
                data["b_boundary_lons"].attrs["unit"]
            )

        # Create the model class
        if not track_b:
            if nlon == 1:
                model = HUXt(
                    v_boundary=v_boundary,
                    cr_num=cr_num,
                    cr_lon_init=cr_lon_init,
                    r_min=r.min(),
                    r_max=r.max(),
                    lon_out=lon,
                    simtime=simtime,
                    dt_scale=dt_scale,
                    latitude=lat,
                    frame=frame,
                    track_cmes=track_cmes,
                )
            elif nlon > 1:
                model = HUXt(
                    v_boundary=v_boundary,
                    cr_num=cr_num,
                    cr_lon_init=cr_lon_init,
                    r_min=r.min(),
                    r_max=r.max(),
                    lon_start=lon.min(),
                    lon_stop=lon.max(),
                    simtime=simtime,
                    dt_scale=dt_scale,
                    latitude=lat,
                    frame=frame,
                    track_cmes=track_cmes,
                )
        elif track_b:
            if nlon == 1:
                model = HUXt(
                    v_boundary=v_boundary,
                    b_boundary=b_boundary,
                    cr_num=cr_num,
                    cr_lon_init=cr_lon_init,
                    r_min=r.min(),
                    r_max=r.max(),
                    lon_out=lon,
                    simtime=simtime,
                    dt_scale=dt_scale,
                    latitude=lat,
                    frame=frame,
                    track_cmes=track_cmes,
                )
            elif nlon > 1:
                model = HUXt(
                    v_boundary=v_boundary,
                    b_boundary=b_boundary,
                    cr_num=cr_num,
                    cr_lon_init=cr_lon_init,
                    r_min=r.min(),
                    r_max=r.max(),
                    lon_start=lon.min(),
                    lon_stop=lon.max(),
                    simtime=simtime,
                    dt_scale=dt_scale,
                    latitude=lat,
                    frame=frame,
                    track_cmes=track_cmes,
                )

        # Reset the longitudes, as when onlyt a wedge is simulated, it gets confused.
        model.lon = lon
        model.nlon = nlon

        model.v_grid = data["v_grid"][()] * u.Unit(data["v_boundary"].attrs["unit"])
        model.cme_particles_r = data["cme_particles_r"][()]
        model.cme_particles_v = data["cme_particles_v"][()]

        if track_b:
            model.b_boundary_lons = b_boundary_lons
            model.b_grid = data["b_grid"][()]
            model.hcs_particles_r = data["hcs_particles_r"][()] * u.Unit(
                data["hcs_particles_r"].attrs["unit"]
            )
        if track_streak:
            model.track_streak = track_streak
            model.streak_particles_r = data["streak_particles_r"][()] * u.Unit(
                data["streak_particles_r"].attrs["unit"]
            )
            model.streak_lon_r0 = data["streak_lon_r0"][()]

        # Create list of the ConeCMEs
        cme_list = []
        all_cmes = data["ConeCMEs"]
        for k in all_cmes:
            cme_data = all_cmes[k]
            t_launch = cme_data["t_launch"][()] * u.Unit(
                cme_data["t_launch"].attrs["unit"]
            )
            lon = cme_data["longitude"][()] * u.Unit(
                cme_data["longitude"].attrs["unit"]
            )
            lat = cme_data["latitude"][()] * u.Unit(cme_data["latitude"].attrs["unit"])
            width = cme_data["width"][()] * u.Unit(cme_data["width"].attrs["unit"])
            thickness = cme_data["thickness"][()] * u.Unit(
                cme_data["thickness"].attrs["unit"]
            )
            thickness = thickness.to("solRad")
            initial_height = cme_data["initial_height"][()] * u.Unit(
                cme_data["initial_height"].attrs["unit"]
            )
            v = cme_data["v"][()] * u.Unit(cme_data["v"].attrs["unit"])

            # check for the new (post 4.2.1) cone CME parameters
            if "cme_expansion" in cme_data:
                cme_expansion = cme_data["cme_expansion"][()]
                cme_fixed_duration = cme_data["cme_fixed_duration"][()]
                fixed_duration = cme_data["fixed_duration"][()] * u.Unit(
                    cme_data["fixed_duration"].attrs["unit"]
                )

                cme = ConeCME(
                    t_launch=t_launch,
                    longitude=lon,
                    latitude=lat,
                    v=v,
                    width=width,
                    thickness=thickness,
                    initial_height=initial_height,
                    cme_expansion=cme_expansion,
                    cme_fixed_duration=cme_fixed_duration,
                    fixed_duration=fixed_duration,
                )
            else:
                cme = ConeCME(
                    t_launch=t_launch,
                    longitude=lon,
                    latitude=lat,
                    v=v,
                    width=width,
                    thickness=thickness,
                    initial_height=initial_height,
                )

            cme.frame = cme_data["frame"][()].decode("utf-8")

            label = cme_data["label"][()].decode("utf-8")
            if label == "None":
                cme.label = None
            else:
                cme.label = label

            # Now sort out coordinates.
            # Use the same dictionary structure as defined in ConeCME._track_
            coords_group = cme_data["coords"]
            coords_data = {
                j: {
                    "time": empty_array,
                    "model_time": empty_array * seconds,
                    "lon": empty_array * model.lon.unit,
                    "r": empty_array * km,
                    "lat": empty_array * rad,
                    "v": empty_array * km_per_s,
                }
                for j in range(len(coords_group))
            }

            for time_key, pos in coords_group.items():
                t = int(time_key.split("_")[2])
                time_out = Time(pos["time"][()], format="isot")
                time_out.format = "jd"
                coords_data[t]["time"] = time_out
                coords_data[t]["model_time"] = pos["model_time"][()] * u.Unit(
                    pos["model_time"].attrs["unit"]
                )
                coords_data[t]["lon"] = pos["lon"][()] * u.Unit(
                    pos["lon"].attrs["unit"]
                )
                coords_data[t]["r"] = pos["r"][()] * u.Unit(pos["r"].attrs["unit"])
                coords_data[t]["v"] = pos["v"][()] * u.Unit(pos["v"].attrs["unit"])
                coords_data[t]["lat"] = pos["lat"][()] * u.Unit(
                    pos["lat"].attrs["unit"]
                )
                coords_data[t]["front_id"] = pos["front_id"][()] * u.Unit(
                    pos["front_id"].attrs["unit"]
                )

            cme.coords = coords_data
            cme_list.append(cme)

        # Update CMEs in model output
        model.cmes = cme_list

    else:
        # File doesn't exist return nothing
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), filepath)

    return model, cme_list


@jit(nopython=True)
def bgrid_from_hcs(hcs_particles_r, input_b_ts, model_time, time_out, r_grid, lons):
    """
    Create the b polarity grid from the tracked HCS positions
    Args:
        hcs_particles_r: HCS r valus as a function of long and time, in km (model.hcs_particles_r)
        input_b_ts : Inner boundary b polarity time series (model.input_b_ts)
        model_time: Time (rel to model start) of inner boundary values (model.model_time)
        time_out : model output time steps
        r_grid: Radial grid in km
        lons : model output longitudes, in radians
    Returns:
        bgrid : b polarity grid as function of long, time, r
    """
    nt = len(time_out)
    nr = len(r_grid)
    nlon = len(lons)
    dr = r_grid[1] - r_grid[0]

    bgrid = np.ones((nt, nr, nlon)) * np.nan
    for ilon in range(nlon):
        # find the closest input longitude to the current longitude
        id_lon = ilon
        for t in range(nt):
            # find the closest input time to the current snapshot time
            thistime = time_out[t]
            id_t = np.argmin(np.abs(model_time - thistime))

            # make all the bgrid at this longitude equal to the inner boundary polarity
            bgrid[t, :, ilon] = input_b_ts[id_t, id_lon]

            # step through each HCS inversion and flip everything beyond each one
            hcs_crossings_r = hcs_particles_r[:, t, 0, ilon]
            hcs_crossings_p = hcs_particles_r[:, t, 1, ilon]

            # hcs crossings are ordered so the further is the first. flip them
            hcs_crossings_r = np.flip(hcs_crossings_r)
            hcs_crossings_p = np.flip(hcs_crossings_p)

            for ihcs, _ in enumerate(hcs_crossings_r):
                if np.isfinite(hcs_crossings_r[ihcs]):
                    # find the r index corresponding to this HCS crossing
                    r_i = np.argmin(np.abs(hcs_crossings_r[ihcs] - r_grid + dr / 2))
                    # flip everything at and beyond this radius
                    if hcs_crossings_p[ihcs] > 0:
                        bgrid[t, r_i:, ilon] = -1.0
                    else:
                        bgrid[t, r_i:, ilon] = 1.0
    return bgrid


def get_version():
    """Returns the version of the HUXt package."""
    return "5.1.0"
