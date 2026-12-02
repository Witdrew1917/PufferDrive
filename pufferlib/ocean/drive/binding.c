#include <Python.h>
#include "drive.h"
#define Env Drive
#define MY_SHARED
#define MY_PUT

static PyObject *py_gui_take_map_request(PyObject *self, PyObject *args) {
    return PyLong_FromLong(gui_take_map_request());
}
static PyObject *py_write_navigation_sidecar(PyObject *self, PyObject *args) {
    const char *map_file;
    int overwrite = 0;
    if (!PyArg_ParseTuple(args, "s|p", &map_file, &overwrite))
        return NULL;
    int result;
    Py_BEGIN_ALLOW_THREADS result = write_znavigation_sidecar(map_file, overwrite);
    Py_END_ALLOW_THREADS if (result < 0) {
        PyErr_Format(PyExc_OSError, "could not write the navigation sidecar of %s", map_file);
        return NULL;
    }
    return PyBool_FromLong(result);
}
static PyObject *vec_cosim_enable(PyObject *self, PyObject *args);
static PyObject *vec_cosim_num_partner_slots(PyObject *self, PyObject *args);
static PyObject *vec_cosim_set_partners(PyObject *self, PyObject *args);
static PyObject *vec_cosim_set_ego(PyObject *self, PyObject *args);
static PyObject *vec_cosim_get_ego_state(PyObject *self, PyObject *args);
static PyObject *vec_cosim_publish_observations(PyObject *self, PyObject *args);
static PyObject *vec_cosim_snapshot(PyObject *self, PyObject *args);
static PyObject *vec_cosim_restore(PyObject *self, PyObject *args);
static PyObject *vec_get_navi_pid_diagnostics(PyObject *self, PyObject *args);
#define MY_METHODS                                                                                                     \
    {"gui_take_map_request", py_gui_take_map_request, METH_NOARGS,                                                     \
     "Pop the interactive viewer's pending map change (-1 previous, +1 next, 0 none)"},                                \
        {"write_navigation_sidecar", py_write_navigation_sidecar, METH_VARARGS,                                        \
         "write_navigation_sidecar(map_file, overwrite=False) -> bool: write the map-intrinsic map_XXX.znavi of a "    \
         "legacy "                                                                                                     \
         "map; returns False when it exists and overwrite is False"},                                                  \
        {"vec_cosim_enable", vec_cosim_enable, METH_VARARGS, "Enable co-simulation on a single-env SDC-only vec env"}, \
        {"vec_cosim_num_partner_slots", vec_cosim_num_partner_slots, METH_VARARGS, "Number of partner slots"},         \
        {"vec_cosim_set_partners", vec_cosim_set_partners, METH_VARARGS,                                               \
         "vec_cosim_set_partners(vec, states (n,7) float32, types (n,) int32)"},                                       \
        {"vec_cosim_set_ego", vec_cosim_set_ego, METH_VARARGS,                                                         \
         "vec_cosim_set_ego(vec, x, y, heading, vx, vy, yaw_rate, a_long, a_lat, steering_angle)"},                    \
        {"vec_cosim_get_ego_state", vec_cosim_get_ego_state, METH_VARARGS,                                             \
         "SDC (x, y, heading, vx, vy, a_long, a_lat, steering_angle)"},                                                \
        {"vec_cosim_publish_observations", vec_cosim_publish_observations, METH_VARARGS,                               \
         "Recompute the SDC's collision state and the observations"},                                                  \
        {"vec_cosim_snapshot", vec_cosim_snapshot, METH_VARARGS, "Snapshot the agents, timestep and logs"},            \
        {"vec_cosim_restore", vec_cosim_restore, METH_VARARGS, "Restore the last snapshot"},                          \
        {"vec_get_navi_pid_diagnostics", vec_get_navi_pid_diagnostics, METH_VARARGS,                                   \
         "vec_get_navi_pid_diagnostics(vec, out (num_agents, NAVI_PID_DIAGNOSTICS) float32): latest NaviPID errors"}
#include "../env_binding.h"

static PyObject *vec_get_navi_pid_diagnostics(PyObject *self, PyObject *args) {
    PyObject *handle, *out_obj;
    if (!PyArg_ParseTuple(args, "OO", &handle, &out_obj))
        return NULL;
    VecEnv *vec = unpack_vecenv(args);
    if (!vec)
        return NULL;
    if (!PyArray_Check(out_obj) || PyArray_TYPE((PyArrayObject *)out_obj) != NPY_FLOAT32 ||
        !PyArray_IS_C_CONTIGUOUS((PyArrayObject *)out_obj)) {
        PyErr_SetString(PyExc_TypeError, "out must be a C-contiguous float32 NumPy array");
        return NULL;
    }
    PyArrayObject *out = (PyArrayObject *)out_obj;
    npy_intp total = 0;
    for (int i = 0; i < vec->num_envs; i++)
        total += vec->envs[i]->active_agent_count;
    if (PyArray_SIZE(out) != total * NAVI_PID_DIAGNOSTICS) {
        PyErr_SetString(PyExc_ValueError, "out must have num_agents * NAVI_PID_DIAGNOSTICS elements");
        return NULL;
    }
    float *base = (float *)PyArray_DATA(out);
    for (int i = 0; i < vec->num_envs; i++) {
        c_get_navi_pid_diagnostics(vec->envs[i], base);
        base += vec->envs[i]->active_agent_count * NAVI_PID_DIAGNOSTICS;
    }
    Py_RETURN_NONE;
}

static Drive *cosim_env(PyObject *args) {
    if (PyTuple_Size(args) < 1) {
        PyErr_SetString(PyExc_TypeError, "missing vec env handle");
        return NULL;
    }
    VecEnv *vec = unpack_vecenv(args);
    if (!vec)
        return NULL;
    if (vec->num_envs != 1) {
        PyErr_SetString(PyExc_ValueError, "co-simulation requires exactly one env");
        return NULL;
    }
    return vec->envs[0];
}

static PyObject *cosim_result(const char *error) {
    if (error) {
        PyErr_SetString(PyExc_RuntimeError, error);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *vec_cosim_enable(PyObject *self, PyObject *args) {
    Drive *env = cosim_env(args);
    return env ? cosim_result(c_cosim_enable(env)) : NULL;
}

static PyObject *vec_cosim_num_partner_slots(PyObject *self, PyObject *args) {
    Drive *env = cosim_env(args);
    return env ? PyLong_FromLong(c_cosim_num_partner_slots(env)) : NULL;
}

static PyObject *vec_cosim_set_partners(PyObject *self, PyObject *args) {
    PyObject *handle, *states_obj, *types_obj;
    if (!PyArg_ParseTuple(args, "OOO", &handle, &states_obj, &types_obj))
        return NULL;
    Drive *env = cosim_env(args);
    if (!env)
        return NULL;
    PyArrayObject *states =
        (PyArrayObject *)PyArray_FROMANY(states_obj, NPY_FLOAT32, 2, 2, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!states)
        return NULL;
    PyArrayObject *types =
        (PyArrayObject *)PyArray_FROMANY(types_obj, NPY_INT32, 1, 1, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED);
    if (!types) {
        Py_DECREF(states);
        return NULL;
    }
    PyObject *result = NULL;
    npy_intp n = PyArray_DIM(states, 0);
    if (PyArray_DIM(states, 1) != 7 || PyArray_DIM(types, 0) != n) {
        PyErr_SetString(PyExc_ValueError, "states must be (n, 7) and types (n,)");
    } else {
        result = cosim_result(
            c_cosim_set_partners(env, (int)n, (const float *)PyArray_DATA(states), (const int *)PyArray_DATA(types)));
    }
    Py_DECREF(states);
    Py_DECREF(types);
    return result;
}

static PyObject *vec_cosim_set_ego(PyObject *self, PyObject *args) {
    PyObject *handle;
    float x, y, heading, vx, vy, yaw_rate, a_long, a_lat, steering_angle;
    if (!PyArg_ParseTuple(args, "Offfffffff", &handle, &x, &y, &heading, &vx, &vy, &yaw_rate, &a_long, &a_lat,
                          &steering_angle))
        return NULL;
    Drive *env = cosim_env(args);
    if (!env)
        return NULL;
    return cosim_result(c_cosim_set_ego(env, x, y, heading, vx, vy, yaw_rate, a_long, a_lat, steering_angle));
}

static PyObject *vec_cosim_get_ego_state(PyObject *self, PyObject *args) {
    Drive *env = cosim_env(args);
    if (!env)
        return NULL;
    float s[8];
    c_cosim_get_ego_state(env, s);
    return Py_BuildValue("(ffffffff)", s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
}

static PyObject *vec_cosim_publish_observations(PyObject *self, PyObject *args) {
    Drive *env = cosim_env(args);
    return env ? cosim_result(c_cosim_publish_observations(env)) : NULL;
}

static PyObject *vec_cosim_snapshot(PyObject *self, PyObject *args) {
    Drive *env = cosim_env(args);
    return env ? cosim_result(c_cosim_snapshot(env)) : NULL;
}

static PyObject *vec_cosim_restore(PyObject *self, PyObject *args) {
    Drive *env = cosim_env(args);
    return env ? cosim_result(c_cosim_restore(env)) : NULL;
}

static int my_put(Env *env, PyObject *args, PyObject *kwargs) {
    PyObject *obs = PyDict_GetItemString(kwargs, "observations");
    if (!PyObject_TypeCheck(obs, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Observations must be a NumPy array");
        return 1;
    }
    PyArrayObject *observations = (PyArrayObject *)obs;
    if (!PyArray_ISCONTIGUOUS(observations)) {
        PyErr_SetString(PyExc_ValueError, "Observations must be contiguous");
        return 1;
    }
    env->observations = PyArray_DATA(observations);

    PyObject *act = PyDict_GetItemString(kwargs, "actions");
    if (!PyObject_TypeCheck(act, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Actions must be a NumPy array");
        return 1;
    }
    PyArrayObject *actions = (PyArrayObject *)act;
    if (!PyArray_ISCONTIGUOUS(actions)) {
        PyErr_SetString(PyExc_ValueError, "Actions must be contiguous");
        return 1;
    }
    env->actions = PyArray_DATA(actions);
    if (PyArray_ITEMSIZE(actions) == sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "Action tensor passed as float64 (pass np.float32 buffer)");
        return 1;
    }

    PyObject *rew = PyDict_GetItemString(kwargs, "rewards");
    if (!PyObject_TypeCheck(rew, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Rewards must be a NumPy array");
        return 1;
    }
    PyArrayObject *rewards = (PyArrayObject *)rew;
    if (!PyArray_ISCONTIGUOUS(rewards)) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be contiguous");
        return 1;
    }
    if (PyArray_NDIM(rewards) != 1) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be 1D");
        return 1;
    }
    env->rewards = PyArray_DATA(rewards);

    PyObject *term = PyDict_GetItemString(kwargs, "terminals");
    if (!PyObject_TypeCheck(term, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Terminals must be a NumPy array");
        return 1;
    }
    PyArrayObject *terminals = (PyArrayObject *)term;
    if (!PyArray_ISCONTIGUOUS(terminals)) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be contiguous");
        return 1;
    }
    if (PyArray_NDIM(terminals) != 1) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be 1D");
        return 1;
    }
    env->terminals = PyArray_DATA(terminals);
    return 0;
}

static PyObject *my_shared(PyObject *self, PyObject *args, PyObject *kwargs) {
    // This function samples maps until we have enough agents to fill the batch.
    // It returns a tuple of (agent_offsets, map_ids, env_count).
    char *map_dir = unpack_str(kwargs, "map_dir");
    int num_agents = unpack(kwargs, "num_agents");
    int num_maps = unpack(kwargs, "num_maps");
    int init_mode = unpack(kwargs, "init_mode");
    int control_mode = unpack(kwargs, "control_mode");
    int sdc_controller = unpack(kwargs, "sdc_controller");
    int non_sdc_controller = unpack(kwargs, "non_sdc_controller");
    int non_vehicle_controller = unpack(kwargs, "non_vehicle_controller");
    int init_steps = unpack(kwargs, "init_steps");
    int goal_behavior = unpack(kwargs, "goal_behavior");
    float goal_target_distance = unpack(kwargs, "goal_target_distance");
    int max_controlled_agents = unpack(kwargs, "max_controlled_agents");

    // Deterministic map sampling
    int seed = unpack(kwargs, "seed");
    srand(seed);

    int total_agent_count = 0;
    int env_count = 0;
    int max_envs = num_agents;
    int maps_checked = 0;

    PyObject *agent_offsets = PyList_New(max_envs + 1);
    PyObject *map_ids = PyList_New(max_envs);

    // printf("map_dir: %s, num_maps: %d\n", map_dir, num_maps);

    // Getting env count
    while (total_agent_count < num_agents && env_count < max_envs) {
        char map_file[512];

        // printf("Sampling map for env %d (total agents so far: %d)\n", env_count, total_agent_count);
        //   Always sample randomly with replacement
        int map_id = rand() % num_maps;

        // printf("Sampling map_id: %d\n", map_id);

        Drive *env = calloc(1, sizeof(Drive));
        env->init_mode = init_mode;
        env->control_mode = control_mode;
        env->sdc_controller = sdc_controller;
        env->non_sdc_controller = non_sdc_controller;
        env->non_vehicle_controller = non_vehicle_controller;
        env->init_steps = init_steps;
        env->goal_behavior = goal_behavior;
        env->goal_target_distance = goal_target_distance;
        env->max_controlled_agents = max_controlled_agents;
        snprintf(map_file, sizeof(map_file), "%s/map_%03d.bin", map_dir, map_id);
        env->entities = load_map_binary(map_file, env);

        // Count the number of controllable agents in map
        set_active_agents(env);

        // Skip map if it doesn't contain any controllable agents
        if (env->active_agent_count == 0) {
            maps_checked++;

            // Safeguard: if we've checked all available maps and found no active agents, raise an error
            if (maps_checked >= num_maps) {
                for (int j = 0; j < env->num_entities; j++) {
                    free_entity(&env->entities[j]);
                }
                free(env->entities);
                free(env->active_agent_indices);
                free(env->static_agent_indices);
                free(env->expert_static_agent_indices);
                free(env->tracks_to_predict_indices);
                free(env);
                Py_DECREF(agent_offsets);
                Py_DECREF(map_ids);
                char error_msg[256];
                sprintf(error_msg, "No controllable agents found in any of the %d available maps", num_maps);
                PyErr_SetString(PyExc_ValueError, error_msg);
                return NULL;
            }

            for (int j = 0; j < env->num_entities; j++) {
                free_entity(&env->entities[j]);
            }
            free(env->entities);
            free(env->active_agent_indices);
            free(env->static_agent_indices);
            free(env->expert_static_agent_indices);
            free(env->tracks_to_predict_indices);
            free(env);
            continue;
        }

        // Store map_id
        PyObject *map_id_obj = PyLong_FromLong(map_id);
        PyList_SetItem(map_ids, env_count, map_id_obj);
        // Store agent offset
        PyObject *offset = PyLong_FromLong(total_agent_count);
        PyList_SetItem(agent_offsets, env_count, offset);
        total_agent_count += env->active_agent_count;
        env_count++;
        for (int j = 0; j < env->num_entities; j++) {
            free_entity(&env->entities[j]);
        }
        free(env->entities);
        free(env->active_agent_indices);
        free(env->static_agent_indices);
        free(env->tracks_to_predict_indices);
        free(env->expert_static_agent_indices);
        free(env);
    }

    if (total_agent_count >= num_agents) {
        total_agent_count = num_agents;
    }

    PyObject *final_total_agent_count = PyLong_FromLong(total_agent_count);
    PyList_SetItem(agent_offsets, env_count, final_total_agent_count);
    PyObject *final_env_count = PyLong_FromLong(env_count);

    // resize lists
    PyObject *resized_agent_offsets = PyList_GetSlice(agent_offsets, 0, env_count + 1);
    PyObject *resized_map_ids = PyList_GetSlice(map_ids, 0, env_count);
    PyObject *tuple = PyTuple_New(3);
    PyTuple_SetItem(tuple, 0, resized_agent_offsets);
    PyTuple_SetItem(tuple, 1, resized_map_ids);
    PyTuple_SetItem(tuple, 2, final_env_count);
    return tuple;
}

static int my_init(Env *env, PyObject *args, PyObject *kwargs) {
    env->human_agent_idx = unpack(kwargs, "human_agent_idx");
    env->ini_file = unpack_str(kwargs, "ini_file");
    env_init_config conf = {0};
    conf.navigation_waypoints = NAVI_DEFAULT_WAYPOINTS;
    conf.navigation_lookahead_distance = ZNAVI_DEFAULT_LOOKAHEAD_DISTANCE;
    conf.navigation_lookahead_norm = ZNAVI_DEFAULT_LOOKAHEAD_NORM;
    conf.navi_pid_speed_gain = 1.0f;
    conf.navi_pid_gap_position_gain = 1.0f;
    conf.navi_pid_gap_velocity_gain = 1.0f;
    conf.navi_pid_lateral_offset_gain = 0.01f;
    conf.navi_pid_heading_gain = 0.25f;
    conf.navi_pid_speed_limit_fraction = 1.0f;
    conf.navi_pid_default_speed = 9.0f;
    conf.navi_pid_speed_lookahead_distance = 20.0f;
    if (ini_parse(env->ini_file, handler, &conf) < 0) {
        printf("Error while loading %s\n", env->ini_file);
    }
    if (kwargs && PyDict_GetItemString(kwargs, "episode_length")) {
        conf.episode_length = (int)unpack(kwargs, "episode_length");
    }
    if (conf.episode_length <= 0) {
        PyErr_SetString(PyExc_ValueError, "episode_length must be > 0 (set in INI or kwargs)");
        return -1;
    }

    // async_resets: default to 1 (training behavior), set 0 for eval
    env->async_resets = conf.async_resets;
    if (kwargs && PyDict_GetItemString(kwargs, "async_resets")) {
        env->async_resets = (int)unpack(kwargs, "async_resets");
    }
// Allow all settings to be overridden via kwargs (ini provides defaults)
#define OVERRIDE_INT(field)                                                                                            \
    if (kwargs && PyDict_GetItemString(kwargs, #field)) {                                                              \
        conf.field = (int)unpack(kwargs, #field);                                                                      \
    }
#define OVERRIDE_FLOAT(field)                                                                                          \
    if (kwargs && PyDict_GetItemString(kwargs, #field)) {                                                              \
        conf.field = (float)unpack(kwargs, #field);                                                                    \
    }

    OVERRIDE_INT(render_mode);
    OVERRIDE_INT(action_type);
    OVERRIDE_INT(dynamics_model);
    OVERRIDE_FLOAT(reward_vehicle_collision);
    OVERRIDE_FLOAT(reward_offroad_collision);
    OVERRIDE_FLOAT(obs_partner_noise_speed);
    OVERRIDE_FLOAT(obs_partner_noise_pos);
    OVERRIDE_FLOAT(reward_goal);
    OVERRIDE_FLOAT(reward_progress_navi);
    OVERRIDE_INT(collision_behavior);
    OVERRIDE_INT(offroad_behavior);
    OVERRIDE_FLOAT(dt);
    OVERRIDE_INT(termination_mode);
    OVERRIDE_INT(init_mode);
    OVERRIDE_INT(control_mode);
    OVERRIDE_INT(goal_behavior);
    OVERRIDE_FLOAT(goal_target_distance);
    OVERRIDE_FLOAT(goal_radius);
    OVERRIDE_FLOAT(goal_speed);
    OVERRIDE_INT(max_controlled_agents);
    OVERRIDE_INT(fix_rewards);
    OVERRIDE_INT(fix_lambdas);
    OVERRIDE_FLOAT(lambda_value);
    OVERRIDE_INT(async_resets);
    OVERRIDE_INT(navigation);
    OVERRIDE_INT(snap_goal_to_navi_endpoint);
    OVERRIDE_INT(zbin_navigation_source);
    OVERRIDE_INT(append_goal_to_navi_lookahead);
    OVERRIDE_INT(navigation_waypoints);
    OVERRIDE_FLOAT(navigation_lookahead_distance);
    OVERRIDE_FLOAT(navigation_lookahead_norm);
    OVERRIDE_FLOAT(navi_pid_speed_gain);
    OVERRIDE_FLOAT(navi_pid_gap_position_gain);
    OVERRIDE_FLOAT(navi_pid_gap_velocity_gain);
    OVERRIDE_FLOAT(navi_pid_lateral_offset_gain);
    OVERRIDE_FLOAT(navi_pid_heading_gain);
    OVERRIDE_FLOAT(navi_pid_speed_limit_fraction);
    OVERRIDE_FLOAT(navi_pid_default_speed);
    OVERRIDE_FLOAT(navi_pid_speed_lookahead_distance);
    OVERRIDE_FLOAT(goal_obs_dropout_prob);
    OVERRIDE_INT(goal_visible_mode);

#undef OVERRIDE_INT
#undef OVERRIDE_FLOAT

    env->action_type = conf.action_type;
    env->dynamics_model = conf.dynamics_model;
    env->reward_vehicle_collision = conf.reward_vehicle_collision;
    env->reward_offroad_collision = conf.reward_offroad_collision;
    env->obs_partner_noise_speed = conf.obs_partner_noise_speed;
    env->obs_partner_noise_pos = conf.obs_partner_noise_pos;
    env->reward_goal = conf.reward_goal;
    env->reward_progress_navi = conf.reward_progress_navi;
    env->fix_rewards = conf.fix_rewards;
    env->fix_lambdas = conf.fix_lambdas;
    env->lambda_value = conf.lambda_value;
    env->episode_length = conf.episode_length;
    env->termination_mode = conf.termination_mode;
    env->collision_behavior = conf.collision_behavior;
    env->offroad_behavior = conf.offroad_behavior;
    env->max_controlled_agents = unpack(kwargs, "max_controlled_agents");
    env->dt = conf.dt;
    env->init_mode = (int)unpack(kwargs, "init_mode");
    env->control_mode = (int)unpack(kwargs, "control_mode");
    env->sdc_controller = (int)unpack(kwargs, "sdc_controller");
    env->non_sdc_controller = (int)unpack(kwargs, "non_sdc_controller");
    env->non_vehicle_controller = (int)unpack(kwargs, "non_vehicle_controller");
    env->goal_behavior = (int)unpack(kwargs, "goal_behavior");
    env->goal_target_distance = (float)unpack(kwargs, "goal_target_distance");
    env->goal_radius = (float)unpack(kwargs, "goal_radius");
    env->goal_speed = (float)unpack(kwargs, "goal_speed");
    env->render_mode = (int)unpack(kwargs, "render_mode");
    char *map_dir = unpack_str(kwargs, "map_dir");
    int map_id = unpack(kwargs, "map_id");
    char map_file[512];
    snprintf(map_file, sizeof(map_file), "%s/map_%03d.bin", map_dir, map_id);
    if (conf.append_goal_to_navi_lookahead != 0 && conf.append_goal_to_navi_lookahead != 1) {
        PyErr_SetString(PyExc_ValueError, "append_goal_to_navi_lookahead must be 0 or 1");
        return -1;
    }
    if (conf.navigation &&
        (conf.navigation_waypoints < 1 || conf.navigation_waypoints > ZNAVI_LOOKAHEAD_WAYPOINTS_MAX)) {
        PyErr_Format(PyExc_ValueError, "navigation_waypoints must be in [1, %d], got %d", ZNAVI_LOOKAHEAD_WAYPOINTS_MAX,
                     conf.navigation_waypoints);
        return -1;
    }
    if (conf.navigation && !(conf.navigation_lookahead_distance > 0.0f &&
                             conf.navigation_lookahead_distance <= conf.navigation_lookahead_norm)) {
        PyErr_Format(PyExc_ValueError,
                     "zpufferdrive navigation needs 0 < navigation_lookahead_distance <= navigation_lookahead_norm, "
                     "got %g and %g",
                     conf.navigation_lookahead_distance, conf.navigation_lookahead_norm);
        return -1;
    }
    if (!(conf.goal_obs_dropout_prob >= 0.0f && conf.goal_obs_dropout_prob <= 1.0f)) {
        PyErr_SetString(PyExc_ValueError, "goal_obs_dropout_prob must be in [0, 1]");
        return -1;
    }
    if (!(conf.goal_visible_mode == 0 || conf.goal_visible_mode == 1 || conf.goal_visible_mode == 2)) {

        PyErr_SetString(PyExc_ValueError, "goal_visible_mode must be (0, 1, or 2)");
        return -1;
    }
    if (conf.snap_goal_to_navi_endpoint != 0 && conf.snap_goal_to_navi_endpoint != 1) {
        PyErr_SetString(PyExc_ValueError, "snap_goal_to_navi_endpoint must be 0 or 1");
        return -1;
    }
    if (conf.zbin_navigation_source != 0 && conf.zbin_navigation_source != 1) {
        PyErr_SetString(PyExc_ValueError, "zbin_navigation_source must be 0 or 1");
        return -1;
    }
    if (!(isfinite(conf.navi_pid_speed_gain) && conf.navi_pid_speed_gain >= 0.0f &&
          isfinite(conf.navi_pid_gap_position_gain) && conf.navi_pid_gap_position_gain >= 0.0f &&
          isfinite(conf.navi_pid_gap_velocity_gain) && conf.navi_pid_gap_velocity_gain >= 0.0f &&
          isfinite(conf.navi_pid_lateral_offset_gain) && conf.navi_pid_lateral_offset_gain >= 0.0f &&
          isfinite(conf.navi_pid_heading_gain) && conf.navi_pid_heading_gain >= 0.0f)) {
        PyErr_SetString(PyExc_ValueError, "navi_pid gains must be finite and >= 0");
        return -1;
    }
    if (!(isfinite(conf.navi_pid_speed_limit_fraction) && conf.navi_pid_speed_limit_fraction >= 0.0f &&
          conf.navi_pid_speed_limit_fraction <= 1.0f)) {
        PyErr_SetString(PyExc_ValueError, "navi_pid_speed_limit_fraction must be in [0, 1]");
        return -1;
    }
    if (!(isfinite(conf.navi_pid_default_speed) && conf.navi_pid_default_speed > 0.0f)) {
        PyErr_SetString(PyExc_ValueError, "navi_pid_default_speed must be finite and > 0");
        return -1;
    }
    if (!(conf.navi_pid_speed_lookahead_distance >= 0.0f &&
          conf.navi_pid_speed_lookahead_distance <= PID_ROUTE_DISTANCE)) {
        PyErr_Format(PyExc_ValueError, "navi_pid_speed_lookahead_distance must be in [0, %d]", (int)PID_ROUTE_DISTANCE);
        return -1;
    }
    env->navigation_enabled = conf.navigation;
    env->record_pid_anchor =
        kwargs && PyDict_GetItemString(kwargs, "record_pid_anchor") && unpack(kwargs, "record_pid_anchor");
    if (env->record_pid_anchor && env->action_type != 0) {
        PyErr_SetString(PyExc_ValueError, "kl_pid_anchor requires discrete actions");
        return -1;
    }
    env->snap_goal_to_navi_endpoint = conf.snap_goal_to_navi_endpoint;
    env->zbin_navigation_source = conf.zbin_navigation_source;
    env->append_goal_to_navi_lookahead = conf.append_goal_to_navi_lookahead;
    env->navigation_waypoints = conf.navigation_waypoints;
    env->navigation_lookahead_distance = conf.navigation_lookahead_distance;
    env->navigation_lookahead_norm = conf.navigation_lookahead_norm;
    env->navi_pid_speed_gain = conf.navi_pid_speed_gain;
    env->navi_pid_gap_position_gain = conf.navi_pid_gap_position_gain;
    env->navi_pid_gap_velocity_gain = conf.navi_pid_gap_velocity_gain;
    env->navi_pid_lateral_offset_gain = conf.navi_pid_lateral_offset_gain;
    env->navi_pid_heading_gain = conf.navi_pid_heading_gain;
    env->navi_pid_speed_limit_fraction = conf.navi_pid_speed_limit_fraction;
    env->navi_pid_default_speed = conf.navi_pid_default_speed;
    env->navi_pid_speed_lookahead_distance = conf.navi_pid_speed_lookahead_distance;
    env->goal_obs_dropout_prob = conf.goal_obs_dropout_prob;
    env->goal_visible_mode = conf.goal_visible_mode;
    int max_agents = unpack(kwargs, "max_agents");
    int init_steps = unpack(kwargs, "init_steps");
    env->num_agents = max_agents;
    env->map_name = strdup(map_file);
    env->init_steps = init_steps;
    env->timestep = init_steps;
    env->async_resets = conf.async_resets;
    init(env);
    return 0;
}

static int my_log(PyObject *dict, Log *log) {
    assign_to_dict(dict, "n", log->n);
    assign_to_dict(dict, "score", log->score);
    assign_to_dict(dict, "offroad_rate", log->offroad_rate);
    assign_to_dict(dict, "collision_rate", log->collision_rate);
    assign_to_dict(dict, "at_fault_collision_rate", log->at_fault_collision_rate);
    assign_to_dict(dict, "episode_length", log->episode_length);
    assign_to_dict(dict, "episode_return", log->episode_return);
    assign_to_dict(dict, "completion_rate", log->completion_rate);
    assign_to_dict(dict, "offroad_per_agent", log->offroad_per_agent);
    assign_to_dict(dict, "collisions_per_agent", log->collisions_per_agent);
    assign_to_dict(dict, "perc_controlled", log->perc_controlled);
    assign_to_dict(dict, "route_progress", log->route_progress);
    assign_to_dict(dict, "lateral_error_avg", log->lateral_error_avg);
    assign_to_dict(dict, "rear_collision_rate", log->rear_collision_rate);
    assign_to_dict(dict, "longitudinal_error_avg", log->longitudinal_error_avg);
    assign_to_dict(dict, "displacement_error_avg", log->displacement_error_avg);
    assign_to_dict(dict, "delta_v_sum", log->delta_v_sum);
    assign_to_dict(dict, "delta_v_max", log->delta_v_max);
    assign_to_dict(dict, "delta_v_count", log->delta_v_count);
    assign_to_dict(dict, "delta_v_under_1mph", log->delta_v_under_1mph);
    //   assign_to_dict(dict, "dnf_rate", log->dnf_rate);
    //  assign_to_dict(dict, "perc_other", log->perc_other);
    //  assign_to_dict(dict, "goals_sampled_this_episode", log->goals_sampled_this_episode);
    //  assign_to_dict(dict, "goals_reached_this_episode", log->goals_reached_this_episode);
    //  assign_to_dict(dict, "speed_at_goal", log->speed_at_goal);
    //   assign_to_dict(dict, "avg_displacement_error", log->avg_displacement_error);
    assign_to_dict(dict, "navi_goal_active_rate", log->navi_goal_active_rate);
    assign_to_dict(dict, "navi_off_route_rate", log->navi_off_route_rate);
    return 0;
}
