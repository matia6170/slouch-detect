package slouch.app

import android.app.AlertDialog
import android.graphics.Typeface
import android.os.Bundle
import android.text.InputType
import android.view.View
import android.view.ViewGroup
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import kotlin.concurrent.thread

/** Built from the SETTINGS list. Changes apply when you go back. */
class SettingsActivity : ComponentActivity() {
    private lateinit var settings: Settings
    private lateinit var store: ModelStore
    private val fields = mutableListOf<Pair<Number, EditText>>()

    private val pickModel = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) {
            saveNumbers()
            Toast.makeText(this, "Testing the model...", Toast.LENGTH_LONG).show()
            thread {
                val result = try {
                    val name = store.load(uri, settings)
                    modelChanged()
                    "Now using: $name"
                } catch (e: Exception) {
                    "Kept the old model. ${e.message}"
                } catch (e: OutOfMemoryError) {
                    "Kept the old model. The new one is too big for this phone."
                }
                runOnUiThread {
                    if (!isFinishing) AlertDialog.Builder(this).setMessage(result).setPositiveButton("OK", null).show()
                    build()
                }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        settings = Settings(this)
        store = ModelStore(this)
        build()
    }

    override fun onPause() {
        saveNumbers()
        super.onPause()
    }

    private fun modelChanged() {
        val changes = getSharedPreferences("models", MODE_PRIVATE)
        changes.edit().putInt("changes", changes.getInt("changes", 0) + 1).commit()
    }

    /** Values out of range are pulled to the nearest allowed one; anything unreadable is ignored. */
    private fun saveNumbers() {
        for ((setting, field) in fields) {
            val value = field.text.toString().replace(',', '.').toDoubleOrNull() ?: continue
            settings[setting.key] = value.coerceIn(setting.min, setting.max).toString().removeSuffix(".0")
        }
    }

    private fun build() {
        fields.clear()
        val gap = (16 * resources.displayMetrics.density).toInt()
        val list = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(gap, gap, gap, gap * 3)
        }
        fun button(label: String, action: () -> Unit) = list.addView(Button(this).apply {
            text = label
            isAllCaps = false
            setOnClickListener { action() }
        })
        fun label(message: String, size: Float, bold: Boolean = false) = list.addView(TextView(this).apply {
            text = message
            textSize = size
            if (bold) setTypeface(null, Typeface.BOLD)
            setPadding(0, gap / 2, 0, 0)
        })

        button("Done") { finish() }
        label("Model", 20f, bold = true)
        label("In use: ${store.name()}", 16f)
        button("Load a model file (.onnx or .zip)") { pickModel.launch(arrayOf("*/*")) }
        if (store.usesCustom) button("Go back to the built-in model") {
            saveNumbers()
            store.removeCustom()
            modelChanged()
            build()
        }
        for (setting in SETTINGS) {
            label(setting.title, if (setting is Heading) 20f else 16f, bold = setting is Heading)
            if (setting.help.isNotEmpty()) label(setting.help, 13f)
            when (setting) {
                is Heading -> {}
                is Toggle -> list.addView(Switch(this).apply {
                    isChecked = settings.on(setting.key)
                    setOnCheckedChangeListener { _, on -> settings[setting.key] = on.toString() }
                })
                is Number -> list.addView(EditText(this).apply {
                    inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL or InputType.TYPE_NUMBER_FLAG_SIGNED
                    setText(settings[setting.key])
                    fields += setting to this
                })
                is Choice -> list.addView(Spinner(this).apply {
                    adapter = ArrayAdapter(context, android.R.layout.simple_spinner_dropdown_item, setting.options.map { it.second })
                    setSelection(setting.options.indexOfFirst { it.first == settings[setting.key] }.coerceAtLeast(0))
                    onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                        override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                            settings[setting.key] = setting.options[position].first
                        }

                        override fun onNothingSelected(parent: AdapterView<*>?) {}
                    }
                })
            }
        }
        button("Reset all settings") {
            settings.reset()
            build()
        }
        setContentView(ScrollView(this).apply {
            fitsSystemWindows = true
            isFocusableInTouchMode = true // keeps the keyboard closed until you tap a field
            addView(list, ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT)
        })
    }
}
